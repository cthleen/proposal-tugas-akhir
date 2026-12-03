"""Mean Teacher untuk nnU-Net v2.8.x (3d_fullres, region-based).

Student = jaringan nnU-Net biasa. Teacher = salinan student yang tidak dilatih dengan gradien; bobotnya
rata-rata bergerak (EMA) dari student. Tiap iterasi: batch berlabel (loss Dice+CE) dan batch tanpa label
(loss konsistensi MSE antara probabilitas student dan teacher, input teacher + noise kecil).
Prediksi akhir memakai bobot teacher: pada akhir training bobot teacher disalin ke network sehingga
checkpoint_final.pth dan validasi akhir = teacher (bobot student disimpan di student_final.pth).
"""
import torch
from torch import autocast
from torch.nn import functional as F  # noqa: F401
from batchgenerators.utilities.file_and_folder_operations import isfile, join

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerSSLBase import nnUNetTrainerSSLBase
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainerMeanTeacher(nnUNetTrainerSSLBase):
    cons_max = 0.1      # bobot konsistensi maksimum (default SSL4MIS)
    ema_decay = 0.99    # teacher = 0.99 teacher + 0.01 student
    noise_std = 0.1     # noise pada input teacher: clamp(N(0, 0.1), -0.2, 0.2)
    noise_clip = 0.2

    def initialize(self):
        super().initialize()
        self.teacher = self.build_network_architecture(
            self.plans_manager, self.configuration_manager, self.num_input_channels,
            self.label_manager.num_segmentation_heads, False).to(self.device)  # tanpa deep supervision: satu keluaran
        self.teacher.load_state_dict(self._student_module().state_dict())
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.train()
        self._step = 0

    @torch.no_grad()
    def _ema_update(self):
        self._step += 1
        a = min(1 - 1 / (self._step + 1), self.ema_decay)
        student = self._student_module()
        for pt, ps in zip(self.teacher.parameters(), student.parameters()):
            pt.mul_(a).add_(ps.detach(), alpha=1 - a)
        for bt, bs in zip(self.teacher.buffers(), student.buffers()):
            bt.copy_(bs)

    def train_step(self, batch):
        data = batch["data"].to(self.device, non_blocking=True)
        target = [t.to(self.device, non_blocking=True) for t in batch["target"]]
        nl = batch["n_labeled"]
        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            out = self.network(data)  # daftar keluaran deep supervision; out[0] = resolusi penuh
            sup = self.loss([o[:nl] for o in out], [t[:nl] for t in target])
            unl = data[nl:]
            with torch.no_grad():
                noise = torch.clamp(torch.randn_like(unl) * self.noise_std, -self.noise_clip, self.noise_clip)
                p_teacher = self._probs(self.teacher(unl + noise).float())
            p_student = self._probs(out[0][nl:].float())
            cons = torch.mean((p_student - p_teacher) ** 2)
            l = sup + self.cons_max * self.ramp() * cons
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        self._ema_update()
        return {"loss": l.detach().cpu().numpy()}

    def save_checkpoint(self, filename):
        super().save_checkpoint(filename)
        if self.local_rank == 0 and not self.disable_checkpointing:
            torch.save({"teacher": self.teacher.state_dict(), "step": self._step}, filename + ".teacher")

    def load_checkpoint(self, filename_or_checkpoint):
        super().load_checkpoint(filename_or_checkpoint)
        if isinstance(filename_or_checkpoint, str) and isfile(filename_or_checkpoint + ".teacher"):
            ck = torch.load(filename_or_checkpoint + ".teacher", map_location=self.device, weights_only=False)
            self.teacher.load_state_dict(ck["teacher"])
            self._step = ck["step"]
        else:
            self._step = self.current_epoch * self.num_iterations_per_epoch

    def on_train_end(self):
        student = self._student_module()
        torch.save(student.state_dict(), join(self.output_folder, "student_final.pth"))
        student.load_state_dict(self.teacher.state_dict())  # prediksi akhir = teacher
        super().on_train_end()
