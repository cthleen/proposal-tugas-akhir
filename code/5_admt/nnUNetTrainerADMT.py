"""Alternate Diverse Teaching (AD-MT) 3D region-based untuk nnU-Net v2.8.x (Zhao dkk., ECCV 2024).

Arsitektur (Pers. 1-9 hlm. 6-8 & §4.2 hlm. 10, 2311.17325v2.pdf):
- 1 trainable student + 2 non-trainable EMA teachers (teacher_1, teacher_2, inisialisasi acak berbeda, ema_decay=0.99).
- `weak_unlabeled_aug = True`: `dl_unl` memakai `weak_tf` (crop langsung `patch_size` + `MirrorTransform`, tanpa
  rotasi/skala dan tanpa augmentasi intensitas) agar `u_weak` bebas double augmentation (§3.1 hlm. 6).
- RPA (Random Periodic Alternate Updating):
  * T_max = max(1, num_iterations_per_epoch // 2) (0.5 epoch = 125 iterasi).
  * Setiap periode acak T_m ~ Uniform{1..T_max}, hanya teacher aktif yang di-EMA update.
  * Giliran teacher_1: augmentasi intensitas kuat A_1 (brightness, contrast, gamma, noise Gaussian).
  * Giliran teacher_2: 3D copy-paste / CutMix A_2 (applied identik ke citra, pseudo-label, dan mask kepercayaan).
- CCM (Conflict-Combating Module, region-based 3 kanal sigmoid):
  * Entropi biner Shannon H(p) = -[p log2(p) + (1-p) log2(1-p)] per kanal sigmoid region.
  * Ensemble berbobot entropi: w_k = exp(-H_k), psi = (w_1 q_t1 + w_2 q_t2) / (w_1 + w_2).
  * Konflik biner (q_t1 > 0.5) != (q_t2 > 0.5): pilih prediksi student q_s jika H_s < H_psi, selainnya psi.
  * Proyeksi hierarki bottom-up (> 0.5): T subset M subset KM.
  * Masking kepercayaan 3D konservatif: conf_mask = (max(p, 1-p) >= tau) & (~changed), tau = 0.75.
  * Loss konsistensi L_u = Dice + BCE pada voxel yang lolos mask; L = L_x + lambda_u * ramp(t) * L_u (lambda_u = 2.0).
- Model evaluasi akhir = student (checkpoint_final.pth; teacher_1/2 disimpan ke teacher_1_final.pth & teacher_2_final.pth).
"""
import random

import torch
from torch import autocast
from batchgenerators.utilities.file_and_folder_operations import isfile, join

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerSSLBase import nnUNetTrainerSSLBase
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainerADMT(nnUNetTrainerSSLBase):
    cons_max = 2.0             # lambda_u maksimum (Zhao dkk., §4.2)
    ema_decay = 0.99           # smoothing EMA untuk kedua teacher
    conf_thresh = 0.75         # ambang kepercayaan tinggi tau = 0.75 (Pers. 9)
    weak_unlabeled_aug = True  # dl_unl memakai weak_tf (crop patch_size + MirrorTransform)

    def initialize(self):
        super().initialize()
        self.teacher_1 = self.build_network_architecture(
            self.plans_manager, self.configuration_manager, self.num_input_channels,
            self.label_manager.num_segmentation_heads, False).to(self.device)
        self.teacher_2 = self.build_network_architecture(
            self.plans_manager, self.configuration_manager, self.num_input_channels,
            self.label_manager.num_segmentation_heads, False).to(self.device)
        for t in (self.teacher_1, self.teacher_2):
            for p in t.parameters():
                p.requires_grad_(False)
            t.eval()
        self.t_max = max(1, self.num_iterations_per_epoch // 2)
        self._step_1 = 0
        self._step_2 = 0
        self._active_teacher = 1
        self._remaining_turns = random.randint(1, self.t_max)

    @staticmethod
    def _binary_entropy(p):
        """Entropi biner Shannon (basis 2, rentang [0, 1]) per voxel per kanal sigmoid."""
        pc = p.clamp(1e-6, 1.0 - 1e-6)
        return -(pc * torch.log2(pc) + (1.0 - pc) * torch.log2(1.0 - pc))

    @staticmethod
    def _multiclass_entropy(p):
        pc = p.clamp(1e-6, 1.0)
        return -(pc * torch.log2(pc)).sum(dim=1, keepdim=True)

    @torch.no_grad()
    def _strong_intensity_aug(self, x):
        """Augmentasi intensitas kuat A_1 (giliran T_1): contrast, brightness, gamma, noise Gaussian."""
        out = x.clone()
        for i in range(out.shape[0]):
            xi = out[i]
            # Contrast scaling di sekitar mean sampel
            c = random.uniform(0.75, 1.25)
            mu = xi.mean()
            xi = (xi - mu) * c + mu
            # Brightness shift
            b = random.uniform(-0.2, 0.2)
            xi = xi + b
            # Gamma transform (dipetakan aman via rentang [min, max])
            lo, hi = xi.min(), xi.max()
            span = (hi - lo).clamp_min(1e-6)
            gamma = random.uniform(0.7, 1.5)
            xi = ((xi - lo) / span).clamp(0.0, 1.0).pow(gamma) * span + lo
            # Gaussian noise
            noise = torch.clamp(torch.randn_like(xi) * 0.1, -0.2, 0.2)
            out[i] = xi + noise
        return out

    def _cutmix_3d_mask(self, spatial_shape):
        """Mask 3D CutMix / Copy-Paste A_2 (giliran T_2): 1 di dalam kotak acak, 0 di luar."""
        mask = torch.zeros((1, 1, *spatial_shape), device=self.device, dtype=torch.float32)
        slices = [slice(None), slice(None)]
        for dim in spatial_shape:
            ratio = random.uniform(0.3, 0.6)
            box = max(1, min(dim - 1, int(round(dim * ratio)))) if dim > 1 else 1
            start = random.randint(0, dim - box)
            slices.append(slice(start, start + box))
        mask[tuple(slices)] = 1.0
        return mask

    @torch.no_grad()
    def _ccm_pseudo_label(self, u_weak):
        """Conflict-Combating Module (Pers. 7-9): kembalikan (q_target, conf_mask, diag)."""
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            q_t1 = self._probs(self.teacher_1(u_weak).float())
            q_t2 = self._probs(self.teacher_2(u_weak).float())
            out_s = self.network(u_weak)
            logits_s = out_s[0] if isinstance(out_s, (list, tuple)) else out_s
            q_s = self._probs(logits_s.float())

        if self.label_manager.has_regions:
            h_t1 = self._binary_entropy(q_t1)
            h_t2 = self._binary_entropy(q_t2)
            w1, w2 = torch.exp(-h_t1), torch.exp(-h_t2)
            psi = (w1 * q_t1 + w2 * q_t2) / (w1 + w2).clamp_min(1e-8)
            h_psi = self._binary_entropy(psi)
            h_s = self._binary_entropy(q_s)
            conflict = (q_t1 > 0.5) != (q_t2 > 0.5)
            use_student = conflict & (h_psi > h_s)
            q_prob = torch.where(use_student, q_s, psi)
            q_target, raw_target, hier_viol = self._project_hierarchy_bottom_up(q_prob)
            conf = torch.maximum(q_prob, 1.0 - q_prob) >= self.conf_thresh
            changed = q_target != raw_target
            conf_mask = (conf & (~changed)).float()
            diag = {
                "hier_viol": hier_viol,
                "conf_ratio": float(conf_mask.mean().item()),
                "changed_ratio": float(changed.float().mean().item()),
                "disagreement": float(conflict.float().mean().item()),
            }
            return q_target, conf_mask, diag

        h_t1 = self._multiclass_entropy(q_t1)
        h_t2 = self._multiclass_entropy(q_t2)
        w1, w2 = torch.exp(-h_t1), torch.exp(-h_t2)
        psi = (w1 * q_t1 + w2 * q_t2) / (w1 + w2).clamp_min(1e-8)
        h_psi = self._multiclass_entropy(psi)
        h_s = self._multiclass_entropy(q_s)
        conflict = (q_t1.argmax(1) != q_t2.argmax(1)).unsqueeze(1)
        use_student = conflict & (h_psi > h_s)
        q_prob = torch.where(use_student, q_s, psi)
        conf_mask = (q_prob.max(dim=1, keepdim=True).values >= self.conf_thresh).float()
        q_target = q_prob.argmax(dim=1, keepdim=True).float()
        diag = {
            "hier_viol": 0.0,
            "conf_ratio": float(conf_mask.mean().item()),
            "changed_ratio": 0.0,
            "disagreement": float(conflict.float().mean().item()),
        }
        return q_target, conf_mask, diag

    @torch.no_grad()
    def _ema_update_active(self):
        student = self._student_module()
        if self._active_teacher == 1:
            self._step_1 += 1
            step, teacher = self._step_1, self.teacher_1
        else:
            self._step_2 += 1
            step, teacher = self._step_2, self.teacher_2
        a = min(1.0 - 1.0 / (step + 1), self.ema_decay)
        for pt, ps in zip(teacher.parameters(), student.parameters()):
            pt.mul_(a).add_(ps.detach(), alpha=1.0 - a)
        for bt, bs in zip(teacher.buffers(), student.buffers()):
            bt.copy_(bs)

        self._remaining_turns -= 1
        if self._remaining_turns <= 0:
            self._active_teacher = 2 if self._active_teacher == 1 else 1
            self._remaining_turns = random.randint(1, self.t_max)

    def train_step(self, batch):
        data = batch["data"].to(self.device, non_blocking=True)
        nl = batch["n_labeled"]
        target = self._prepare_labeled_target(batch["target"], nl)
        x_l, u_weak = data[:nl], data[nl:]

        q_target, conf_mask, ccm_diag = self._ccm_pseudo_label(u_weak)

        if self._active_teacher == 1:
            u_strong = self._strong_intensity_aug(u_weak)
        else:
            m_cm = self._cutmix_3d_mask(u_weak.shape[2:])
            if u_weak.shape[0] > 1:
                u_p = torch.roll(u_weak, shifts=1, dims=0)
                q_p = torch.roll(q_target, shifts=1, dims=0)
                c_p = torch.roll(conf_mask, shifts=1, dims=0)
            else:
                u_p = torch.flip(u_weak, dims=[2])
                q_p = torch.flip(q_target, dims=[2])
                c_p = torch.flip(conf_mask, dims=[2])
            u_strong = u_weak * (1.0 - m_cm) + u_p * m_cm
            q_target = q_target * (1.0 - m_cm) + q_p * m_cm
            conf_mask = conf_mask * (1.0 - m_cm) + c_p * m_cm

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            out = self.network(torch.cat([x_l, u_strong], dim=0))
            if isinstance(out, (list, tuple)):
                sup = self.loss([o[:nl] for o in out], target)
                logits_u = out[0][nl:].float()
            else:
                sup = self.loss(out[:nl], target)
                logits_u = out[nl:].float()
            unsup = self._region_dice_bce(logits_u, q_target, mask=conf_mask, signed_dice=False)
            w = self.cons_max * self.ramp()
            loss = sup + w * unsup

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        self._ema_update_active()
        self._log_diag(
            sup_loss=sup.detach().item(),
            unsup_loss=unsup.detach().item(),
            weighted_unsup=(w * unsup.detach()).item(),
            **ccm_diag,
            **self._pseudo_pos_diag(q_target),
        )
        return {"loss": loss.detach().cpu().numpy()}

    def save_checkpoint(self, filename):
        super().save_checkpoint(filename)
        if self.local_rank == 0 and not self.disable_checkpointing:
            torch.save({
                "teacher_1": self.teacher_1.state_dict(),
                "teacher_2": self.teacher_2.state_dict(),
                "step_1": self._step_1,
                "step_2": self._step_2,
                "active_teacher": self._active_teacher,
                "remaining_turns": self._remaining_turns,
            }, filename + ".admt")

    def load_checkpoint(self, filename_or_checkpoint):
        super().load_checkpoint(filename_or_checkpoint)
        if isinstance(filename_or_checkpoint, str):
            sidecar = filename_or_checkpoint + ".admt"
            if isfile(sidecar):
                ck = torch.load(sidecar, map_location=self.device, weights_only=False)
                self.teacher_1.load_state_dict(ck["teacher_1"])
                self.teacher_2.load_state_dict(ck["teacher_2"])
                self._step_1 = ck["step_1"]
                self._step_2 = ck["step_2"]
                self._active_teacher = ck["active_teacher"]
                self._remaining_turns = ck["remaining_turns"]
            elif self.current_epoch > 0:
                raise FileNotFoundError(
                    f"AD-MT resume gagal: sidecar teacher tidak ditemukan ({sidecar}) pada epoch {self.current_epoch}"
                )

    def on_train_end(self):
        if self.local_rank == 0:
            torch.save(self.teacher_1.state_dict(), join(self.output_folder, "teacher_1_final.pth"))
            torch.save(self.teacher_2.state_dict(), join(self.output_folder, "teacher_2_final.pth"))
        super().on_train_end()  # checkpoint_final.pth & evaluasi akhir = student (Zhao dkk., §3.3)
