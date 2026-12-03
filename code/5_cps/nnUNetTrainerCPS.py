"""Cross Pseudo Supervision (CPS) untuk nnU-Net v2.8.x (3d_fullres, region-based).

Dua jaringan A dan B dengan bobot awal berbeda dilatih bersamaan, masing-masing dengan optimizer sendiri.
Tiap iterasi: batch berlabel (loss Dice+CE untuk A dan B) dan batch tanpa label: tiap jaringan memakai
prediksi keras (hard) jaringan lain sebagai target (BCE untuk region-based). Loss_A = sup_A + w * CPS(A, tebakan B),
Loss_B simetris, w naik dari 0 ke cps_max. Model A adalah model final (checkpoint_final.pth); B disimpan di
model_B_final.pth. Model mana yang dievaluasi (A, B, atau gabungan) belum diputuskan.
"""
import torch
from torch import autocast
from torch.nn import functional as F
from batchgenerators.utilities.file_and_folder_operations import isfile, join

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerSSLBase import nnUNetTrainerSSLBase
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainerCPS(nnUNetTrainerSSLBase):
    cons_max = 0.5  # bobot CPS maksimum (dari catatan Cathleen: "berdasarkan paper 3D-CPS"; belum diverifikasi)

    def initialize(self):
        super().initialize()
        self.network_b = self.build_network_architecture(
            self.plans_manager, self.configuration_manager, self.num_input_channels,
            self.label_manager.num_segmentation_heads, self.enable_deep_supervision).to(self.device)  # init acak berbeda dari A
        net_a = self.network  # configure_optimizers memakai self.network: tukar sementara
        self.network = self.network_b
        self.optimizer_b, self.lr_scheduler_b = self.configure_optimizers()
        self.network = net_a

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self.network_b.train()
        self.lr_scheduler_b.step(self.current_epoch)

    def _cps(self, logits, other_logits):
        if self.label_manager.has_regions:
            return F.binary_cross_entropy_with_logits(logits, (torch.sigmoid(other_logits) > 0.5).float())
        return F.cross_entropy(logits, other_logits.argmax(1))

    def train_step(self, batch):
        data = batch["data"].to(self.device, non_blocking=True)
        target = [t.to(self.device, non_blocking=True) for t in batch["target"]]
        nl = batch["n_labeled"]
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer_b.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            out_a, out_b = self.network(data), self.network_b(data)
            sup_a = self.loss([o[:nl] for o in out_a], [t[:nl] for t in target])
            sup_b = self.loss([o[:nl] for o in out_b], [t[:nl] for t in target])
            la, lb = out_a[0][nl:].float(), out_b[0][nl:].float()
            w = self.cons_max * self.ramp()
            loss_a = sup_a + w * self._cps(la, lb.detach())
            loss_b = sup_b + w * self._cps(lb, la.detach())
            total = loss_a + loss_b  # grafik A dan B terpisah (target saling di-detach)
        opts = (self.optimizer, self.optimizer_b)
        nets = (self.network, self.network_b)
        if self.grad_scaler is not None:
            self.grad_scaler.scale(total).backward()
            for o in opts:
                self.grad_scaler.unscale_(o)
        else:
            total.backward()
        for n in nets:
            torch.nn.utils.clip_grad_norm_(n.parameters(), 12)
        for o in opts:
            if self.grad_scaler is not None:
                self.grad_scaler.step(o)
            else:
                o.step()
        if self.grad_scaler is not None:
            self.grad_scaler.update()
        return {"loss": loss_a.detach().cpu().numpy()}

    def save_checkpoint(self, filename):
        super().save_checkpoint(filename)
        if self.local_rank == 0 and not self.disable_checkpointing:
            torch.save({"network_b": self.network_b.state_dict(), "optimizer_b": self.optimizer_b.state_dict()},
                       filename + ".b")

    def load_checkpoint(self, filename_or_checkpoint):
        super().load_checkpoint(filename_or_checkpoint)
        if isinstance(filename_or_checkpoint, str) and isfile(filename_or_checkpoint + ".b"):
            ck = torch.load(filename_or_checkpoint + ".b", map_location=self.device, weights_only=False)
            self.network_b.load_state_dict(ck["network_b"])
            self.optimizer_b.load_state_dict(ck["optimizer_b"])

    def on_train_end(self):
        torch.save(self.network_b.state_dict(), join(self.output_folder, "model_B_final.pth"))
        super().on_train_end()
