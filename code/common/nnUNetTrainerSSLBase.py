"""Dasar trainer semi-supervised (Mean Teacher, BCP, AD-MT, CPS) untuk nnU-Net v2.8.x.

Dipasang ke nnunetv2/training/nnUNetTrainer/ oleh `python -m common.install_trainers`.

Dataset SSL lengan 10% (pl_semua_10[_s<seed>]): 34 CT berlabel + 308 CT tanpa label (mask M_i3 dari S-10 baru
hanya untuk panduan lokasi oversampling foreground bawaan nnU-Net 1 dari 2 patch = 50%; `_PairedLoader` membuang
total `target` batch unlabeled sehingga label tidak pernah sampai ke trainer). Daftar berlabel dibaca dari file
JSON di variabel lingkungan SSL_LABELED_JSON (mis. splits/labeled_10.json).

Tiap iterasi: satu batch berlabel dan satu batch tanpa label (masing-masing berukuran batch nnU-Net, default 2),
digabung: data = [berlabel | tanpa label], target = hanya target berlabel (`n_labeled` sampel).

Flag subclass:
- `weak_unlabeled_aug = False` (default: `dl_unl` memakai `tr_tf` identik `dl_lab`, dipakai BCP & CPS).
  Diaktifkan `True` HANYA pada `nnUNetTrainerADMT` (`weak_tf`: crop langsung `patch_size` + `MirrorTransform`,
  tanpa rotasi/skala dan tanpa augmentasi intensitas).

Pengaturan uji cepat lewat variabel lingkungan: SSL_TRAINER_EPOCHS, SSL_TRAINER_ITERS, SSL_TRAINER_VAL_ITERS.
"""
import json
import math
import os

import torch
from torch.nn import functional as F
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgeneratorsv2.transforms.nnunet.seg_to_onehot import MoveSegAsOneHotToDataTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from batchgeneratorsv2.transforms.utils.nnunet_masking import MaskImageTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA


class _PairedLoader:
    """Menggabungkan batch berlabel dan tanpa label secara anti-kebocoran:
    `data` di-concat ([berlabel | tanpa label]), `target` HANYA berasal dari batch berlabel (`b["target"]` dibuang
    total sebelum sampai ke trainer), dan `n_labeled` = jumlah sampel berlabel.
    """

    def __init__(self, labeled, unlabeled):
        self.labeled, self.unlabeled = labeled, unlabeled

    def __iter__(self):
        return self

    def __next__(self):
        a, b = next(self.labeled), next(self.unlabeled)
        return {"data": torch.cat([a["data"], b["data"]]), "target": a["target"], "n_labeled": a["data"].shape[0]}

    def _finish(self):
        for it in (self.labeled, self.unlabeled):
            if hasattr(it, "_finish"):
                it._finish()


class nnUNetTrainerSSLBase(nnUNetTrainer):
    cons_max = 0.1              # bobot konsistensi/CPS maksimum (diganti subclass)
    ramp_fraction = 0.4         # bobot naik dari 0 ke maksimum selama 40% epoch pertama
    weak_unlabeled_aug = False  # True HANYA di nnUNetTrainerADMT (weak_tf: crop patch_size + MirrorTransform)

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("SSL_TRAINER_EPOCHS", 500))
        self.num_iterations_per_epoch = int(os.environ.get("SSL_TRAINER_ITERS", self.num_iterations_per_epoch))
        self.num_val_iterations_per_epoch = int(os.environ.get("SSL_TRAINER_VAL_ITERS", self.num_val_iterations_per_epoch))
        self._has_kits_hierarchy = False
        self._diag_sums = {}
        self._diag_counts = {}

    def _region_tuples(self):
        if not self.label_manager.has_regions:
            return None
        out = []
        for r in self.label_manager.foreground_regions:
            if isinstance(r, (list, tuple)):
                out.append(tuple(sorted(int(x) for x in r)))
            else:
                out.append((int(r),))
        return out

    def initialize(self):
        super().initialize()
        self._has_kits_hierarchy = False
        if self.label_manager.has_regions:
            r_tuples = self._region_tuples()
            if len(r_tuples) == 3:
                expected = [(1, 2, 3), (2, 3), (2,)]
                if r_tuples != expected:
                    raise RuntimeError(
                        f"Urutan foreground_regions tidak sesuai hierarki KiTS23 (KM, M, T) {expected}: "
                        f"ditemukan {r_tuples}"
                    )
                self._has_kits_hierarchy = True

    # ----- util
    def ramp(self):
        """Faktor 0..1: exp(-5 (1-t)^2), t = epoch / (ramp_fraction * num_epochs)."""
        t = min(1.0, self.current_epoch / max(1.0, self.ramp_fraction * self.num_epochs))
        return math.exp(-5.0 * (1.0 - t) ** 2)

    def _probs(self, logits):
        return torch.sigmoid(logits) if self.label_manager.has_regions else torch.softmax(logits, 1)

    def _student_module(self):
        if self.is_ddp:
            raise RuntimeError("trainer SSL hanya mendukung 1 GPU")
        mod = self.network
        return mod._orig_mod if hasattr(mod, "_orig_mod") else mod

    def _prepare_labeled_target(self, batch_target, nl):
        """Pindahkan target ke device dan pastikan panjang batch target persis sama dengan `n_labeled`."""
        if isinstance(batch_target, (list, tuple)):
            target = [t.to(self.device, non_blocking=True) for t in batch_target]
            n_t = target[0].shape[0]
        else:
            target = batch_target.to(self.device, non_blocking=True)
            n_t = target.shape[0]
        if n_t != nl:
            raise RuntimeError(
                f"Kebocoran target unlabeled terdeteksi: target batch={n_t} != n_labeled={nl}"
            )
        return target

    def _project_hierarchy_bottom_up(self, probs):
        """Ambang keras `> 0.5` (identik decoder nnU-Net `label_handling.py`) + proyeksi hierarki bottom-up.

        Untuk 3 region KiTS23 (kanal 0=KM, 1=M, 2=T; T subset M subset KM):
            target[:, 1] |= target[:, 2]
            target[:, 0] |= target[:, 1]
        Mengembalikan `(target_float, raw_float, violation_rate)`.
        """
        raw = probs > 0.5
        target = raw.clone()
        if self.label_manager.has_regions and target.shape[1] == 3 and self._has_kits_hierarchy:
            target[:, 1] |= target[:, 2]
            target[:, 0] |= target[:, 1]
        violation_rate = float((target != raw).float().mean().item())
        return target.float(), raw.float(), violation_rate

    def _pseudo_pos_diag(self, target):
        """Proporsi voxel pseudo-positif per region (KM/M/T) untuk logging diagnostik."""
        if self.label_manager.has_regions and target.shape[1] == 3:
            t = target.detach().float()
            return {
                "pseudo_pos_km": float(t[:, 0].mean().item()),
                "pseudo_pos_m": float(t[:, 1].mean().item()),
                "pseudo_pos_t": float(t[:, 2].mean().item()),
            }
        return {"pseudo_pos_fg": float((target.detach() > 0).float().mean().item())}

    def _log_diag(self, **metrics):
        """Akumulasi metrik diagnostik ringan (skalar Python) sepanjang 1 epoch."""
        for k, v in metrics.items():
            if v is None:
                continue
            val = float(v)
            self._diag_sums[k] = self._diag_sums.get(k, 0.0) + val
            self._diag_counts[k] = self._diag_counts.get(k, 0) + 1

    def on_train_epoch_start(self):
        self._diag_sums = {}
        self._diag_counts = {}
        super().on_train_epoch_start()

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        if self._diag_counts:
            parts = [
                f"{k}={self._diag_sums[k] / self._diag_counts[k]:.5f}"
                for k in self._diag_sums
                if self._diag_counts.get(k, 0) > 0
            ]
            if parts:
                self.print_to_log_file(f"SSL_diag epoch={self.current_epoch}: " + ", ".join(parts))

    def _region_dice_bce(self, logits, target, mask=None, signed_dice=False):
        """Loss Dice + BCE (region-based) atau Dice + CE (multiclass) dengan mask 3D opsional.

        signed_dice=True mengembalikan BCE - Dice (skala sama dengan DC_and_BCE_loss bawaan nnU-Net);
        signed_dice=False mengembalikan BCE + (1 - Dice) >= 0 (untuk suku loss konsistensi tambahan).
        """
        logits = logits.float()
        axes = tuple(range(2, logits.ndim))
        smooth = 1e-5
        if self.label_manager.has_regions:
            if self.label_manager.ignore_label is not None and target.shape[1] == logits.shape[1] + 1:
                target = target[:, :-1]
            target = target.float()
            if mask is not None:
                m_exp = mask.float().expand_as(logits)
                denom = m_exp.sum()
                if denom < 1e-6:
                    return logits.sum() * 0.0
                bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * m_exp).sum() / denom
                probs = torch.sigmoid(logits)
                intersect = (probs * target * m_exp).sum(axes)
                sum_pred = (probs * m_exp).sum(axes)
                sum_gt = (target * m_exp).sum(axes)
            else:
                bce = F.binary_cross_entropy_with_logits(logits, target)
                probs = torch.sigmoid(logits)
                intersect = (probs * target).sum(axes)
                sum_pred = probs.sum(axes)
                sum_gt = target.sum(axes)
            if self.configuration_manager.batch_dice:
                intersect = intersect.sum(0)
                sum_pred = sum_pred.sum(0)
                sum_gt = sum_gt.sum(0)
            dc = ((2.0 * intersect + smooth) / (sum_pred + sum_gt + smooth).clamp_min(1e-8)).mean()
            return bce + (-dc if signed_dice else (1.0 - dc))

        if target.ndim == logits.ndim and target.shape[1] == 1:
            target_idx = target[:, 0].long()
        elif target.ndim == logits.ndim:
            target_idx = target.argmax(1).long()
        else:
            target_idx = target.long()
        if mask is not None:
            m = mask.float()
            m_sp = (m[:, 0] if m.ndim == logits.ndim else m).expand_as(target_idx)
            denom = m_sp.sum()
            if denom < 1e-6:
                return logits.sum() * 0.0
            ce = (F.cross_entropy(logits, target_idx, reduction="none") * m_sp).sum() / denom
            m_ch = m_sp.unsqueeze(1)
        else:
            ce = F.cross_entropy(logits, target_idx)
            m_ch = None
        probs = torch.softmax(logits, dim=1)[:, 1:]
        oh = F.one_hot(target_idx, num_classes=logits.shape[1]).movedim(-1, 1).float()[:, 1:]
        if m_ch is not None:
            intersect = (probs * oh * m_ch).sum(axes)
            sum_pred = (probs * m_ch).sum(axes)
            sum_gt = (oh * m_ch).sum(axes)
        else:
            intersect = (probs * oh).sum(axes)
            sum_pred = probs.sum(axes)
            sum_gt = oh.sum(axes)
        if self.configuration_manager.batch_dice:
            intersect = intersect.sum(0)
            sum_pred = sum_pred.sum(0)
            sum_gt = sum_gt.sum(0)
        dc = ((2.0 * intersect + smooth) / (sum_pred + sum_gt + smooth).clamp_min(1e-8)).mean()
        return ce + (-dc if signed_dice else (1.0 - dc))

    def _ssl_keys(self):
        labeled_json = os.environ.get("SSL_LABELED_JSON", "").strip()
        if not labeled_json:
            raise RuntimeError("Variabel lingkungan SSL_LABELED_JSON belum diisi")
        with open(labeled_json, encoding="utf-8") as f:
            info = json.load(f)
        tr_keys, val_keys = self.do_split()
        info_lab = set(info.get("labeled", []))
        info_unl = set(info.get("unlabeled", []))
        val_set = set(val_keys)
        labeled = [k for k in tr_keys if k in info_lab]
        unlabeled = [k for k in tr_keys if k in info_unl]
        lab_set, unl_set = set(labeled), set(unlabeled)
        if (
            not labeled
            or not unlabeled
            or (lab_set & unl_set)
            or (lab_set & val_set)
            or (unl_set & val_set)
        ):
            raise RuntimeError(
                f"Validasi kunci SSL gagal ({labeled_json}): labeled={len(labeled)}, unlabeled={len(unlabeled)}, "
                f"irisan_lab_unl={len(lab_set & unl_set)}, irisan_lab_val={len(lab_set & val_set)}, "
                f"irisan_unl_val={len(unl_set & val_set)}"
            )
        extra_tr = set(tr_keys) - (lab_set | unl_set)
        if extra_tr:
            raise RuntimeError(
                f"Ada {len(extra_tr)} kasus train di luar manifest SSL ({labeled_json}): {sorted(extra_tr)[:5]}"
            )
        if len(labeled) != len(info_lab) or len(unlabeled) != len(info_unl):
            raise RuntimeError(
                f"Jumlah kasus train tidak cocok dengan manifest ({labeled_json}): "
                f"labeled={len(labeled)}/{len(info_lab)}, unlabeled={len(unlabeled)}/{len(info_unl)}"
            )
        return labeled, unlabeled, val_keys

    @staticmethod
    def get_weak_transforms(
        mirror_axes,
        deep_supervision_scales,
        use_mask_for_norm=None,
        is_cascaded=False,
        foreground_labels=None,
        regions=None,
        ignore_label=None,
    ):
        """Augmentasi lemah untuk `u_weak` pada AD-MT: HANYA MirrorTransform (+ konversi seg/DS).

        `dl_unl` memotong langsung ke `patch_size` (`ps_init = patch_size`), tanpa `SpatialTransform`
        rotasi/skala dan tanpa augmentasi intensitas (noise/blur/brightness/contrast/gamma/low-res).
        """
        transforms = []
        if mirror_axes is not None and len(mirror_axes) > 0:
            transforms.append(MirrorTransform(allowed_axes=mirror_axes))
        if use_mask_for_norm is not None and any(use_mask_for_norm):
            transforms.append(
                MaskImageTransform(
                    apply_to_channels=[i for i in range(len(use_mask_for_norm)) if use_mask_for_norm[i]],
                    channel_idx_in_seg=0,
                    set_outside_to=0,
                )
            )
        transforms.append(RemoveLabelTansform(-1, 0))
        if is_cascaded:
            transforms.append(
                MoveSegAsOneHotToDataTransform(
                    source_channel_idx=1,
                    all_labels=foreground_labels,
                    remove_channel_from_source=True,
                )
            )
        if regions is not None:
            transforms.append(
                ConvertSegmentationToRegionsTransform(
                    regions=list(regions) + [ignore_label] if ignore_label is not None else regions,
                    channel_in_seg=0,
                )
            )
        if deep_supervision_scales is not None:
            transforms.append(DownsampleSegForDSTransform(ds_scales=deep_supervision_scales))
        return ComposeTransforms(transforms)

    def _augmenter(self, dl, procs):
        if procs == 0:
            return SingleThreadedAugmenter(dl, None)
        return NonDetMultiThreadedAugmenter(data_loader=dl, transform=None, num_processes=procs,
                                            num_cached=max(6, procs // 2), seeds=None,
                                            pin_memory=self.device.type == "cuda", wait_time=0.002)

    # ----- data
    def get_dataloaders(self):
        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        rotation, dummy2d, initial_patch, mirror = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        regions = self.label_manager.foreground_regions if self.label_manager.has_regions else None
        tr_tf = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror, dummy2d, use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels, regions=regions,
            ignore_label=self.label_manager.ignore_label)
        val_tf = self.get_validation_transforms(ds_scales, is_cascaded=self.is_cascaded,
                                                foreground_labels=self.label_manager.foreground_labels, regions=regions,
                                                ignore_label=self.label_manager.ignore_label)
        if self.weak_unlabeled_aug:
            unl_tf = self.get_weak_transforms(
                mirror, ds_scales, use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
                is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
                regions=regions, ignore_label=self.label_manager.ignore_label)
            unl_ps_init = patch_size
        else:
            unl_tf = tr_tf
            unl_ps_init = initial_patch

        lab, unl, val = self._ssl_keys()
        mk = lambda keys: self.dataset_class(self.preprocessed_dataset_folder, keys,  # noqa: E731
                                             folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)
        loader = lambda ds, ps_init, tf, fg: nnUNetDataLoader(  # noqa: E731
            ds, self.batch_size, ps_init, patch_size, self.label_manager, oversample_foreground_percent=fg,
            sampling_probabilities=None, pad_sides=None, transforms=tf, probabilistic_oversampling=self.probabilistic_oversampling)
        dl_lab = loader(mk(lab), initial_patch, tr_tf, self.oversample_foreground_percent)
        dl_unl = loader(mk(unl), unl_ps_init, unl_tf, self.oversample_foreground_percent)
        dl_val = loader(mk(val), patch_size, val_tf, self.oversample_foreground_percent)
        n = get_allowed_n_proc_DA()
        half = max(1, n // 2) if n else 0
        gen_lab, gen_unl = self._augmenter(dl_lab, half), self._augmenter(dl_unl, half)
        gen_val = self._augmenter(dl_val, max(1, n // 2) if n else 0)
        paired = _PairedLoader(gen_lab, gen_unl)
        next(paired), next(gen_val)  # pemanasan
        aug_mode = "weak_tf (crop+mirror)" if self.weak_unlabeled_aug else "tr_tf (sama dengan berlabel)"
        self.print_to_log_file(
            f"SSL: {len(lab)} CT berlabel, {len(unl)} CT tanpa label, {len(val)} CT val; "
            f"batch = {self.batch_size} berlabel + {self.batch_size} tanpa label; "
            f"unl_aug={aug_mode}; fg_oversample={self.oversample_foreground_percent} "
            f"(probabilistic={self.probabilistic_oversampling}); unlabeled target dibuang di _PairedLoader"
        )
        return paired, gen_val

    def on_train_end(self):
        self.dataloader_train._finish()
        super().on_train_end()
