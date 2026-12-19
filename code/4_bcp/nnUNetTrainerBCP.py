"""Bidirectional Copy-Paste (BCP) 3D region-based untuk nnU-Net v2.8.x (Bai dkk., CVPR 2023).

Arsitektur (Pers. 1-10, hlm. 4-5 Bai dkk., 2023):
- 1 student + 1 EMA teacher (ema_decay = 0.99 dengan warmup min(1 - 1/(step+1), 0.99)).
- Inisialisasi bobot student & teacher dari checkpoint pretrain S-10 (seed yang sama) WAJIB lewat variabel
  lingkungan SSL_PRETRAIN_CKPT saat training baru (fail-fast bila kosong atau file tidak ada).
- Augmentasi `dl_lab` dan `dl_unl` identik (`weak_unlabeled_aug = False`, memakai `tr_tf` nnU-Net untuk mencegah
  intensity seam shortcut).
- Mask 3D zero-centered M in {0, 1}^{D x H x W} dengan rasio kotak nol beta = 2/3.
- Bidirectional copy-paste:
      X_in  = X_l * M + X_u * (1 - M)
      X_out = X_u' * M + X_l' * (1 - M)
  dan target campuran GT + pseudo-label sigmoid teacher (ambang > 0.5 + proyeksi hierarki bottom-up T subset M
  subset KM; tanpa LCC karena KiTS23 memiliki 2 ginjal dan dapat memiliki lesi multipel).
- Loss Dice + BCE region-based pada bagian berlabel (bobot 1) dan bagian pseudo-label (bobot alpha = 0.5).
- Model evaluasi akhir = student (checkpoint_final.pth; teacher disimpan di teacher_final.pth).
"""
import os
import random

import numpy as np
import torch
from torch import autocast
from torch.nn import functional as F
from batchgenerators.utilities.file_and_folder_operations import isfile, join

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerSSLBase import nnUNetTrainerSSLBase
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainerBCP(nnUNetTrainerSSLBase):
    ema_decay = 0.99
    bcp_beta = 2.0 / 3.0       # ukuran kotak nol = beta * (D, H, W) (Bai dkk., §4.3)
    bcp_alpha = 0.5            # bobot kontribusi voxel pseudo-label (Bai dkk., Pers. 6-7 & §4.3)
    weak_unlabeled_aug = False  # tr_tf identik di dl_lab & dl_unl (cegah intensity seam shortcut)

    def _compute_ds_weights(self):
        if not self.enable_deep_supervision:
            return [1.0]
        scales = self._get_deep_supervision_scales()
        weights = np.array([1.0 / (2 ** i) for i in range(len(scales))], dtype=np.float64)
        weights[-1] = 0.0
        weights = weights / weights.sum()
        return weights.tolist()

    def _load_required_pretrain(self):
        ckpt_path = os.environ.get("SSL_PRETRAIN_CKPT", "").strip()
        if not ckpt_path:
            raise RuntimeError(
                "BCP wajib diinisialisasi dari checkpoint pretrain S-10 saat mulai training baru: "
                "set variabel lingkungan SSL_PRETRAIN_CKPT (atau lewat common.train --pretrain-ckpt)."
            )
        if not isfile(ckpt_path):
            raise FileNotFoundError(f"SSL_PRETRAIN_CKPT tidak ditemukan: {ckpt_path}")
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        sd = ck["network_weights"] if isinstance(ck, dict) and "network_weights" in ck else ck
        clean_sd = {}
        student_keys = set(self._student_module().state_dict().keys())
        for k, v in sd.items():
            nk = k
            if nk not in student_keys and nk.startswith("module."):
                nk = nk[7:]
            if nk not in student_keys and nk.startswith("_orig_mod."):
                nk = nk[10:]
            clean_sd[nk] = v
        self._student_module().load_state_dict(clean_sd)
        self.teacher.load_state_dict(clean_sd)
        self.print_to_log_file(f"BCP: bobot student & teacher diinisialisasi dari {ckpt_path}")

    def initialize(self):
        super().initialize()
        self.teacher = self.build_network_architecture(
            self.plans_manager, self.configuration_manager, self.num_input_channels,
            self.label_manager.num_segmentation_heads, False).to(self.device)
        self.teacher.load_state_dict(self._student_module().state_dict())
        if not getattr(self, "_resuming_from_ckpt", False):
            self._load_required_pretrain()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()
        self._step = 0
        self._ds_weights = self._compute_ds_weights()

    @torch.no_grad()
    def _ema_update(self):
        self._step += 1
        a = min(1.0 - 1.0 / (self._step + 1), self.ema_decay)
        student = self._student_module()
        for pt, ps in zip(self.teacher.parameters(), student.parameters()):
            pt.mul_(a).add_(ps.detach(), alpha=1.0 - a)
        for bt, bs in zip(self.teacher.buffers(), student.buffers()):
            bt.copy_(bs)

    def _zero_centered_mask(self, spatial_shape):
        """Mask biner M in {0, 1}^{1 x 1 x D x H x W}: 0 di kotak bagian dalam berukuran beta*(D,H,W), 1 di luar."""
        mask = torch.ones((1, 1, *spatial_shape), device=self.device, dtype=torch.float32)
        slices = [slice(None), slice(None)]
        for dim in spatial_shape:
            box = max(1, min(dim - 1, int(round(dim * self.bcp_beta)))) if dim > 1 else 1
            start = random.randint(0, dim - box)
            slices.append(slice(start, start + box))
        mask[tuple(slices)] = 0.0
        return mask

    def train_step(self, batch):
        data = batch["data"].to(self.device, non_blocking=True)
        nl = batch["n_labeled"]
        target = self._prepare_labeled_target(batch["target"], nl)
        target_list = target if isinstance(target, (list, tuple)) else [target]
        x_l, x_u = data[:nl], data[nl:]
        x_l_p = torch.roll(x_l, shifts=1, dims=0)
        x_u_p = torch.roll(x_u, shifts=1, dims=0)

        with torch.no_grad():
            with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
                logits_u = self.teacher(x_u)
            p_u = self._probs(logits_u.float())
            if self.label_manager.has_regions:
                # Ambang > 0.5 + proyeksi hierarki bottom-up (tanpa LCC agar 2 ginjal & lesi multipel utuh)
                y_u, _, hier_viol = self._project_hierarchy_bottom_up(p_u)
            else:
                y_u = p_u.argmax(1, keepdim=True).float()
                hier_viol = 0.0

        mask = self._zero_centered_mask(x_l.shape[2:])
        x_in = x_l * mask + x_u * (1.0 - mask)
        x_out = x_u_p * mask + x_l_p * (1.0 - mask)
        x_mix = torch.cat([x_in, x_out], dim=0)

        self.optimizer.zero_grad(set_to_none=True)
        sup_acc = 0.0
        unsup_acc = 0.0
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            out = self.network(x_mix)
            if not isinstance(out, (list, tuple)):
                out = [out]
            total_loss = 0.0
            for s, w_s in enumerate(self._ds_weights):
                if w_s <= 0.0:
                    continue
                o_s = out[s]
                o_in, o_out = o_s[:nl], o_s[nl:]
                y_l_s = target_list[s].float()
                if y_l_s.shape[0] != nl:
                    raise RuntimeError(f"Kebocoran target unlabeled di BCP skala {s}: {y_l_s.shape[0]} != {nl}")
                if self.label_manager.has_regions and self.label_manager.ignore_label is not None and y_l_s.shape[1] == o_in.shape[1] + 1:
                    y_l_s = y_l_s[:, :-1]
                if s == 0:
                    m_s, y_u_s = mask, y_u
                else:
                    m_s = F.interpolate(mask, size=o_in.shape[2:], mode="nearest")
                    y_u_s = F.interpolate(y_u, size=o_in.shape[2:], mode="nearest")
                y_l_p_s = torch.roll(y_l_s, shifts=1, dims=0)
                y_u_p_s = torch.roll(y_u_s, shifts=1, dims=0)
                y_in_s = y_l_s * m_s + y_u_s * (1.0 - m_s)
                y_out_s = y_u_p_s * m_s + y_l_p_s * (1.0 - m_s)
                l_in_sup = self._region_dice_bce(o_in, y_in_s, mask=m_s, signed_dice=True)
                l_in_unsup = self._region_dice_bce(o_in, y_in_s, mask=1.0 - m_s, signed_dice=True)
                l_out_sup = self._region_dice_bce(o_out, y_out_s, mask=1.0 - m_s, signed_dice=True)
                l_out_unsup = self._region_dice_bce(o_out, y_out_s, mask=m_s, signed_dice=True)
                l_sup_s = 0.5 * (l_in_sup + l_out_sup)
                l_unsup_s = 0.5 * (l_in_unsup + l_out_unsup)
                total_loss = total_loss + w_s * (l_sup_s + self.bcp_alpha * l_unsup_s)
                sup_acc += w_s * float(l_sup_s.detach().item())
                unsup_acc += w_s * float(l_unsup_s.detach().item())

        if self.grad_scaler is not None:
            self.grad_scaler.scale(total_loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        self._ema_update()
        self._log_diag(
            sup_loss=sup_acc,
            unsup_loss=unsup_acc,
            weighted_unsup=self.bcp_alpha * unsup_acc,
            hier_viol=hier_viol,
            **self._pseudo_pos_diag(y_u),
        )
        return {"loss": total_loss.detach().cpu().numpy()}

    def save_checkpoint(self, filename):
        super().save_checkpoint(filename)
        if self.local_rank == 0 and not self.disable_checkpointing:
            torch.save({"teacher": self.teacher.state_dict(), "step": self._step}, filename + ".teacher")

    def load_checkpoint(self, filename_or_checkpoint):
        self._resuming_from_ckpt = True
        try:
            super().load_checkpoint(filename_or_checkpoint)
        finally:
            self._resuming_from_ckpt = False
        if isinstance(filename_or_checkpoint, str):
            sidecar = filename_or_checkpoint + ".teacher"
            if isfile(sidecar):
                ck = torch.load(sidecar, map_location=self.device, weights_only=False)
                self.teacher.load_state_dict(ck["teacher"])
                self._step = ck["step"]
            elif self.current_epoch > 0:
                raise FileNotFoundError(
                    f"BCP resume gagal: sidecar teacher tidak ditemukan ({sidecar}) pada epoch {self.current_epoch}"
                )
            else:
                self._step = 0
        else:
            self._step = self.current_epoch * self.num_iterations_per_epoch

    def on_train_end(self):
        if self.local_rank == 0:
            torch.save(self.teacher.state_dict(), join(self.output_folder, "teacher_final.pth"))
        super().on_train_end()  # checkpoint_final.pth & evaluasi akhir = student (Bai dkk., §3.3)
