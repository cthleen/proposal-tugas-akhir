"""Trainer offline pseudo-labeling 500 epoch dengan Balanced GT:Pseudo = 1:1 via `sampling_probabilities`.

Dipakai untuk seluruh skenario offline lengan 10% (`S-PL`, `S-PLstab`, `S-PLrand`) agar eksposur patch GT
antar-metode offline setara (ekspektasi 1,00 patch GT/iterasi pada batch 2, tanpa duplikasi file).

Daftar kasus GT dibaca dinamis per seed dari file JSON pada variabel lingkungan `SSL_LABELED_JSON`
(mis. `splits/labeled_10.json`, `splits/labeled_10_s8760.json`, `splits/labeled_10_s432.json`).

Pengaturan uji cepat lewat variabel lingkungan: PLBAL_TRAINER_EPOCHS, PLBAL_TRAINER_ITERS, PLBAL_TRAINER_VAL_ITERS.
Dipasang ke nnunetv2/training/nnUNetTrainer/ oleh `python -m common.install_trainers`.
"""
import json
import os

import numpy as np
import torch
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_500epochs
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA


class nnUNetTrainer_500epochs_PLBalanced(nnUNetTrainer_500epochs):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("PLBAL_TRAINER_EPOCHS", 500))
        self.num_iterations_per_epoch = int(os.environ.get("PLBAL_TRAINER_ITERS", self.num_iterations_per_epoch))
        self.num_val_iterations_per_epoch = int(os.environ.get("PLBAL_TRAINER_VAL_ITERS", self.num_val_iterations_per_epoch))

    @staticmethod
    def compute_balanced_probabilities(identifiers, labeled_ids, unlabeled_ids=None):
        """Susun array probabilitas sampling GT:Pseudo = 0.5:0.5 mengikuti urutan `identifiers`."""
        ids = list(identifiers)
        if not ids:
            raise RuntimeError("PLBalanced: daftar kasus train kosong")
        gt_set = set(labeled_ids)
        is_gt = np.array([k in gt_set for k in ids], dtype=bool)
        n_gt = int(is_gt.sum())
        n_ps = int((~is_gt).sum())
        if n_gt == 0 or n_ps == 0:
            raise RuntimeError(
                f"PLBalanced memerlukan kasus GT dan pseudo-label secara bersamaan "
                f"(n_gt={n_gt}, n_ps={n_ps}, total={len(ids)})"
            )
        if unlabeled_ids is not None:
            unl_set = set(unlabeled_ids)
            if gt_set & unl_set:
                raise RuntimeError(f"PLBalanced: irisan labeled & unlabeled di manifest: {sorted(gt_set & unl_set)[:5]}")
            extra = [k for k, g in zip(ids, is_gt) if not g and k not in unl_set]
            if extra:
                raise RuntimeError(f"PLBalanced: kasus pseudo-label di luar manifest unlabeled: {extra[:5]}")
        probs = np.where(is_gt, 0.5 / n_gt, 0.5 / n_ps).astype(np.float64)
        probs = probs / probs.sum()
        sum_gt = float(probs[is_gt].sum())
        sum_ps = float(probs[~is_gt].sum())
        if abs(sum_gt - 0.5) > 1e-6 or abs(sum_ps - 0.5) > 1e-6:
            raise RuntimeError(
                f"PLBalanced: total probabilitas tidak seimbang 0.5/0.5 (sum_gt={sum_gt:.9f}, sum_ps={sum_ps:.9f})"
            )
        return probs, n_gt, n_ps, sum_gt, sum_ps

    def _load_labeled_manifest(self):
        labeled_json = os.environ.get("SSL_LABELED_JSON", "").strip()
        if not labeled_json:
            raise RuntimeError("PLBalanced: variabel lingkungan SSL_LABELED_JSON belum diisi")
        with open(labeled_json, encoding="utf-8") as f:
            info = json.load(f)
        return labeled_json, info

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()
        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        regions = self.label_manager.foreground_regions if self.label_manager.has_regions else None
        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=regions, ignore_label=self.label_manager.ignore_label)
        val_transforms = self.get_validation_transforms(
            deep_supervision_scales, is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=regions, ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        if set(dataset_tr.identifiers) & set(dataset_val.identifiers):
            raise RuntimeError("PLBalanced: kebocoran kasus val ke train terdeteksi")

        labeled_json, info = self._load_labeled_manifest()
        probs, n_gt, n_ps, sum_gt, sum_ps = self.compute_balanced_probabilities(
            dataset_tr.identifiers, info.get("labeled", []), info.get("unlabeled")
        )
        if n_gt != len(set(info.get("labeled", []))):
            raise RuntimeError(
                f"PLBalanced: jumlah kasus GT di train ({n_gt}) != manifest ({len(set(info.get('labeled', [])))})"
            )

        dl_tr = nnUNetDataLoader(
            dataset_tr, self.batch_size, initial_patch_size, self.configuration_manager.patch_size,
            self.label_manager, oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=probs, pad_sides=None, transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)
        if list(dl_tr.indices) != list(dataset_tr.identifiers):
            raise RuntimeError("PLBalanced: urutan dl_tr.indices tidak cocok dengan dataset_tr.identifiers")

        dl_val = nnUNetDataLoader(
            dataset_val, self.batch_size, self.configuration_manager.patch_size,
            self.configuration_manager.patch_size, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None, transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(
                data_loader=dl_tr, transform=None, num_processes=allowed_num_processes,
                num_cached=max(6, allowed_num_processes // 2), seeds=None,
                pin_memory=self.device.type == "cuda", wait_time=0.002)
            mt_gen_val = NonDetMultiThreadedAugmenter(
                data_loader=dl_val, transform=None, num_processes=max(1, allowed_num_processes // 2),
                num_cached=max(3, allowed_num_processes // 4), seeds=None,
                pin_memory=self.device.type == "cuda", wait_time=0.002)

        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        self.print_to_log_file(
            f"PLBalanced: {n_gt} CT GT (sum_p={sum_gt:.6f}) + {n_ps} CT pseudo-label (sum_p={sum_ps:.6f}); "
            f"balanced GT:Pseudo = 1:1 via sampling_probabilities ({labeled_json})"
        )
        return mt_gen_train, mt_gen_val
