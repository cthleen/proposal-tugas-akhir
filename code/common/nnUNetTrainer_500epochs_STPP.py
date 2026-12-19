"""Trainer supervised 500 epoch yang menyimpan 3 checkpoint untuk ST++ (Yang dkk., CVPR 2022).

Subclass ringan nnUNetTrainer_500epochs: selain checkpoint_final.pth (akhir pelatihan), otomatis menyimpan
checkpoint_stpp_1.pth pada round(num_epochs / 3) (epoch 167 untuk 500 epoch) dan checkpoint_stpp_2.pth pada
round(2 * num_epochs / 3) (epoch 333 untuk 500 epoch).

Pengaturan uji cepat lewat variabel lingkungan: STPP_TRAINER_EPOCHS, STPP_TRAINER_ITERS, STPP_TRAINER_VAL_ITERS.
Dipasang ke nnunetv2/training/nnUNetTrainer/ oleh `python -m common.install_trainers`.
"""
import os

import torch
from batchgenerators.utilities.file_and_folder_operations import join

from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_500epochs


class nnUNetTrainer_500epochs_STPP(nnUNetTrainer_500epochs):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("STPP_TRAINER_EPOCHS", 500))
        self.num_iterations_per_epoch = int(os.environ.get("STPP_TRAINER_ITERS", self.num_iterations_per_epoch))
        self.num_val_iterations_per_epoch = int(os.environ.get("STPP_TRAINER_VAL_ITERS", self.num_val_iterations_per_epoch))
        e1 = round(self.num_epochs / 3)
        e2 = round(2 * self.num_epochs / 3)
        self._stpp_epochs = {}
        if 1 <= e1 < self.num_epochs:
            self._stpp_epochs[e1] = 1
        if 1 <= e2 < self.num_epochs and e2 != e1:
            self._stpp_epochs[e2] = 2

    def on_train_start(self):
        super().on_train_start()
        self.print_to_log_file(
            f"ST++: akan menyimpan checkpoint perantara pada epoch {sorted(self._stpp_epochs)} "
            f"(total {self.num_epochs} epoch) selain checkpoint_final.pth"
        )

    def on_epoch_end(self):
        completed = self.current_epoch + 1
        super().on_epoch_end()
        if completed in self._stpp_epochs:
            idx = self._stpp_epochs[completed]
            self.current_epoch -= 1  # save_checkpoint mencatat current_epoch + 1
            try:
                self.save_checkpoint(join(self.output_folder, f"checkpoint_stpp_{idx}.pth"))
            finally:
                self.current_epoch += 1
            self.print_to_log_file(f"ST++: menyimpan checkpoint_stpp_{idx}.pth pada epoch {completed}/{self.num_epochs}")
