"""Dasar trainer semi-supervised (Mean Teacher dan CPS) untuk nnU-Net v2.8.x.

Dipasang ke nnunetv2/training/nnUNetTrainer/ oleh `python -m common.install_trainers`.

Dataset 506: CT berlabel + CT tanpa label (mask kosong) di train; CT val berlabel. Daftar berlabel dibaca dari
file JSON di variabel lingkungan SSL_LABELED_JSON (splits/labeled_25.json). Tiap iterasi: satu batch berlabel
dan satu batch tanpa label (masing-masing berukuran batch nnU-Net, default 2), digabung: data = [berlabel | tanpa label].

Pengaturan uji cepat lewat variabel lingkungan: SSL_TRAINER_EPOCHS, SSL_TRAINER_ITERS, SSL_TRAINER_VAL_ITERS.
"""
import json
import math
import os

import torch
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA


class _PairedLoader:
    """Menggabungkan batch berlabel dan tanpa label: data/target di-concat, 'n_labeled' = jumlah berlabel."""

    def __init__(self, labeled, unlabeled):
        self.labeled, self.unlabeled = labeled, unlabeled

    def __iter__(self):
        return self

    def __next__(self):
        a, b = next(self.labeled), next(self.unlabeled)
        target = [torch.cat([x, y]) for x, y in zip(a["target"], b["target"])]
        return {"data": torch.cat([a["data"], b["data"]]), "target": target, "n_labeled": a["data"].shape[0]}

    def _finish(self):
        for it in (self.labeled, self.unlabeled):
            if hasattr(it, "_finish"):
                it._finish()


class nnUNetTrainerSSLBase(nnUNetTrainer):
    cons_max = 0.1          # bobot konsistensi/CPS maksimum (diganti subclass)
    ramp_fraction = 0.4     # bobot naik dari 0 ke maksimum selama 40% epoch pertama (kurva sigmoid)

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("SSL_TRAINER_EPOCHS", 500))
        self.num_iterations_per_epoch = int(os.environ.get("SSL_TRAINER_ITERS", self.num_iterations_per_epoch))
        self.num_val_iterations_per_epoch = int(os.environ.get("SSL_TRAINER_VAL_ITERS", self.num_val_iterations_per_epoch))

    # ----- util
    def ramp(self):
        """Faktor 0..1: exp(-5 (1-t)^2), t = epoch / (ramp_fraction * num_epochs)."""
        t = min(1.0, self.current_epoch / max(1.0, self.ramp_fraction * self.num_epochs))
        return math.exp(-5.0 * (1.0 - t) ** 2)

    def _probs(self, logits):
        return torch.sigmoid(logits) if self.label_manager.has_regions else torch.softmax(logits, 1)

    def _student_module(self):
        assert not self.is_ddp, "trainer SSL hanya mendukung 1 GPU"
        mod = self.network
        return mod._orig_mod if hasattr(mod, "_orig_mod") else mod

    def _ssl_keys(self):
        info = json.load(open(os.environ["SSL_LABELED_JSON"], encoding="utf-8"))
        tr_keys, val_keys = self.do_split()
        labeled = [k for k in tr_keys if k in set(info["labeled"])]
        unlabeled = [k for k in tr_keys if k in set(info["unlabeled"])]
        assert labeled and unlabeled, "dataset ini harus berisi CT berlabel dan tanpa label (dataset 506)"
        return labeled, unlabeled, val_keys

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
        lab, unl, val = self._ssl_keys()
        mk = lambda keys: self.dataset_class(self.preprocessed_dataset_folder, keys,  # noqa: E731
                                             folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)
        loader = lambda ds, ps_init, tf, fg: nnUNetDataLoader(  # noqa: E731
            ds, self.batch_size, ps_init, patch_size, self.label_manager, oversample_foreground_percent=fg,
            sampling_probabilities=None, pad_sides=None, transforms=tf, probabilistic_oversampling=self.probabilistic_oversampling)
        dl_lab = loader(mk(lab), initial_patch, tr_tf, self.oversample_foreground_percent)
        dl_unl = loader(mk(unl), initial_patch, tr_tf, 0.0)  # mask kosong: tidak ada foreground untuk di-oversample
        dl_val = loader(mk(val), patch_size, val_tf, self.oversample_foreground_percent)
        n = get_allowed_n_proc_DA()
        half = max(1, n // 2) if n else 0
        gen_lab, gen_unl = self._augmenter(dl_lab, half), self._augmenter(dl_unl, half)
        gen_val = self._augmenter(dl_val, max(1, n // 2) if n else 0)
        paired = _PairedLoader(gen_lab, gen_unl)
        next(paired), next(gen_val)  # pemanasan
        self.print_to_log_file(f"SSL: {len(lab)} CT berlabel, {len(unl)} CT tanpa label, {len(val)} CT val; "
                               f"batch = {self.batch_size} berlabel + {self.batch_size} tanpa label")
        return paired, gen_val

    def on_train_end(self):
        self.dataloader_train._finish()
        super().on_train_end()
