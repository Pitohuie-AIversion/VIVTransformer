import torch
import numpy as np
from torch.utils.data import Dataset


class PressureDataset(Dataset):
    def __init__(self, merged_file_path):
        self.data = torch.load(merged_file_path, map_location="cpu")
        self.in_pressures = self.data['in_pressure']
        self.pressures = self.data['pressure']
        self.time_steps = np.asarray(self.data['time_steps'])

        if self.in_pressures.ndim < 2 or self.pressures.shape[:2] != self.in_pressures.shape[:2]:
            raise ValueError("Input and target pressures must share case and time dimensions")
        cases, self.steps_per_case = self.in_pressures.shape[:2]
        shape = (cases, self.steps_per_case)
        if self.time_steps.shape == (self.steps_per_case,):
            # All cases share this time axis. Avoid allocating a copy per case.
            self.time_steps = np.broadcast_to(self.time_steps, shape)
        elif self.time_steps.shape != shape:
            raise ValueError(f"Expected time_steps shape {(self.steps_per_case,)} or {shape}")

        self.num_samples = cases * self.steps_per_case

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        if not -self.num_samples <= idx < self.num_samples:
            raise IndexError(idx)
        reynolds_idx, time_step_idx = divmod(idx, self.steps_per_case)

        in_press_flat = self.in_pressures[reynolds_idx, time_step_idx].reshape(-1)
        pressure_flat = self.pressures[reynolds_idx, time_step_idx].reshape(-1)
        time_step = self.time_steps[reynolds_idx, time_step_idx]

        return in_press_flat, pressure_flat, time_step
