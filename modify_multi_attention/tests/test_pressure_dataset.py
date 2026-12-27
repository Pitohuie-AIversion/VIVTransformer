"""Regression tests for case/time indexing and shared timestamps."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modify_multi_attention.data.dataset import PressureDataset


def make_dataset(tmp_path, times):
    x = torch.arange(2 * 3 * 20 * 20, dtype=torch.float32).reshape(2, 3, 20, 20).transpose(-1, -2)
    y = torch.arange(2 * 3 * 200 * 200, dtype=torch.float32).reshape(2, 3, 200, 200).transpose(-1, -2)
    path = tmp_path / "pressure.pt"
    torch.save({"in_pressure": x, "pressure": y, "time_steps": times}, path)
    return PressureDataset(path)


def test_shared_axis_and_noncontiguous_fields(tmp_path):
    ds = make_dataset(tmp_path, torch.arange(3))
    assert ds.time_steps.shape == (2, 3)
    assert np.shares_memory(ds.time_steps[0], ds.time_steps[1])
    assert len(ds) == 6
    x, y, t = ds[-1]
    assert t == 2
    assert torch.equal(x, ds.in_pressures[1, 2].flatten())
    assert torch.equal(y, ds.pressures[1, 2].flatten())
    for index in (-7, 6):
        with pytest.raises(IndexError):
            ds[index]


def test_per_case_times(tmp_path):
    ds = make_dataset(tmp_path, torch.arange(6).reshape(2, 3))
    assert [ds[i][2] for i in range(len(ds))] == list(range(6))


def test_incompatible_time_axis(tmp_path):
    with pytest.raises(ValueError, match="time_steps"):
        make_dataset(tmp_path, torch.arange(2))


def test_training_entrypoints_share_loader(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import main
    import main2

    assert main.PressureDataset is main2.PressureDataset is PressureDataset
