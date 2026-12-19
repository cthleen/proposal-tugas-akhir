"""3D Cross Pseudo Supervision (3D-CPS) untuk nnU-Net v2.8.x (Chen dkk., CVPR 2021; Huang Y. dkk., 2022, Pers. 1-3 hlm. 5).

Dua jaringan A dan B dengan arsitektur sama, inisialisasi bobot berbeda, dan optimizer terpisah dilatih bersamaan:
- Input `data` (`tr_tf` nnU-Net) yang SAMA PERSIS dikirim ke jaringan A dan B (tanpa derau Gaussian tambahan;
  perturbation diversity datang dari inisialisasi & optimasi terpisah dua jaringan sesuai Chen 2021 & Huang 2022 hlm. 4).
- L_sup: loss supervised bawaan nnU-Net (Dice + BCE dengan deep supervision) pada patch berlabel untuk A dan B.
- L_cps = L_cps^l + L_cps^u (tanpa faktor 0.5): cross-pseudo supervision dengan Dice + BCE terhadap label keras
  jaringan lawan (ambang > 0.5 + proyeksi hierarki bottom-up T subset M subset KM) pada patch berlabel maupun
  tanpa label (Pers. 1-3 Huang dkk., 2022 hlm. 5).
- Total loss per jaringan: L = L_sup + w(t) * L_cps, w(t) naik LINEAR dari 0 ke lambda_max = 0.5 selama 40% epoch
  pertama (epoch 0 -> 200 untuk 500 epoch), lalu konstan 0.5.
- Model evaluasi akhir = jaringan A (checkpoint_final.pth); jaringan B disimpan di model_B_final.pth.
"""
import torch
from torch import autocast
from batchgenerators.utilities.file_and_folder_operations import isfile, join

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerSSLBase import nnUNetTrainerSSLBase
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainerCPS(nnUNetTrainerSSLBase):
    cons_max = 0.5              # lambda_max = 0.5 (Huang Y. dkk., 2022, Pers. 3 hlm. 5)
    weak_unlabeled_aug = False  # tr_tf identik untuk A & B tanpa derau tambahan

    def ramp(self):
        """Ramp LINEAR 0 -> 1 selama ramp_fraction * num_epochs pertama (w: 0 -> 0.5 pada epoch 200, lalu konstan)."""
        return min(1.0, self.current_epoch / max(1.0, self.ramp_fraction * self.num_epochs))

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
        """L_cps = Dice + BCE (region-based) atau Dice + CE (multiclass) terhadap label keras jaringan lawan."""
        if self.label_manager.has_regions:
            hard, _, hier_viol = self._project_hierarchy_bottom_up(torch.sigmoid(other_logits))
        else:
            hard = other_logits.argmax(1, keepdim=True).float()
            hier_viol = 0.0
        return self._region_dice_bce(logits, hard, mask=None, signed_dice=False), hard, hier_viol

    def train_step(self, batch):
        data = batch["data"].to(self.device, non_blocking=True)
        nl = batch["n_labeled"]
        target = self._prepare_labeled_target(batch["target"], nl)
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer_b.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            out_a, out_b = self.network(data), self.network_b(data)
            if isinstance(out_a, (list, tuple)):
                sup_a = self.loss([o[:nl] for o in out_a], target)
                sup_b = self.loss([o[:nl] for o in out_b], target)
                la = out_a[0].float()
                lb = out_b[0].float()
            else:
                sup_a = self.loss(out_a[:nl], target)
                sup_b = self.loss(out_b[:nl], target)
                la = out_a.float()
                lb = out_b.float()
            # L_cps = L_cps^l + L_cps^u (Pers. 1-3 Huang dkk., 2022 hlm. 5, tanpa faktor 0.5)
            cps_a_l, _, viol_b_l = self._cps(la[:nl], lb[:nl].detach())
            cps_a_u, hard_b_u, viol_b_u = self._cps(la[nl:], lb[nl:].detach())
            cps_b_l, _, viol_a_l = self._cps(lb[:nl], la[:nl].detach())
            cps_b_u, hard_a_u, viol_a_u = self._cps(lb[nl:], la[nl:].detach())
            cps_a = cps_a_l + cps_a_u
            cps_b = cps_b_l + cps_b_u
            w = self.cons_max * self.ramp()
            loss_a = sup_a + w * cps_a
            loss_b = sup_b + w * cps_b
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

        with torch.no_grad():
            if self.label_manager.has_regions:
                disagree = float(((torch.sigmoid(la) > 0.5) != (torch.sigmoid(lb) > 0.5)).float().mean().item())
            else:
                disagree = float((la.argmax(1) != lb.argmax(1)).float().mean().item())
            hier_viol = 0.25 * (viol_a_l + viol_a_u + viol_b_l + viol_b_u)
            pseudo_pos = self._pseudo_pos_diag(0.5 * (hard_a_u + hard_b_u))

        self._log_diag(
            sup_a=sup_a.detach().item(),
            sup_b=sup_b.detach().item(),
            cps_a=cps_a.detach().item(),
            cps_b=cps_b.detach().item(),
            weighted_unsup=float(w * 0.5 * (cps_a.detach().item() + cps_b.detach().item())),
            disagreement=disagree,
            hier_viol=hier_viol,
            **pseudo_pos,
        )
        return {"loss": loss_a.detach().cpu().numpy()}

    def save_checkpoint(self, filename):
        super().save_checkpoint(filename)
        if self.local_rank == 0 and not self.disable_checkpointing:
            torch.save({"network_b": self.network_b.state_dict(), "optimizer_b": self.optimizer_b.state_dict()},
                       filename + ".b")

    def load_checkpoint(self, filename_or_checkpoint):
        super().load_checkpoint(filename_or_checkpoint)
        if isinstance(filename_or_checkpoint, str):
            sidecar = filename_or_checkpoint + ".b"
            if isfile(sidecar):
                ck = torch.load(sidecar, map_location=self.device, weights_only=False)
                self.network_b.load_state_dict(ck["network_b"])
                self.optimizer_b.load_state_dict(ck["optimizer_b"])
            elif self.current_epoch > 0:
                raise FileNotFoundError(
                    f"3D-CPS resume gagal: sidecar network_b tidak ditemukan ({sidecar}) pada epoch {self.current_epoch}"
                )

    def on_train_end(self):
        if self.local_rank == 0:
            torch.save(self.network_b.state_dict(), join(self.output_folder, "model_B_final.pth"))
        super().on_train_end()  # checkpoint_final.pth & evaluasi akhir = jaringan A
