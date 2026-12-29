"""Small CPU examples with known per-sample errors and an early stopping point."""

from importlib import import_module
from pathlib import Path
import sys

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class Bias(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(0.0))

    def forward(self, fields, times):
        return self.value.expand(len(fields), 1)


def loader(targets, batch_size=2):
    data = TensorDataset(torch.zeros(len(targets), 1), torch.tensor(targets).float().view(-1, 1),
                         torch.arange(len(targets)))
    return DataLoader(data, batch_size=batch_size)


@pytest.fixture(params=["main", "main2"])
def entry(request, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    module = import_module(request.param)
    if request.param == "main2":
        monkeypatch.setattr(module, "model_folder", str(tmp_path))
        monkeypatch.setattr(module, "plot_losses", lambda *args: None)
    return module


def test_partial_batch_counts_only_its_samples(entry, capsys):
    model = Bias()
    data = loader([0, 0, 3])
    result = entry.train_model(model, data, data, data, nn.MSELoss(),
                               torch.optim.SGD(model.parameters(), lr=0), num_epochs=1, device="cpu")
    expected = (0 + 0 + 9) / 3
    if entry.__name__ == "main":
        for history in result[1:]:
            assert history == pytest.approx([expected])
    else:
        out = capsys.readouterr().out
        for label in ("Train", "Valid", "Final Test"):
            assert f"{label} Loss: {expected:.4f}" in out


@pytest.mark.parametrize("epochs", [2, 4], ids=["completed", "early-stop"])
def test_returns_best_model_and_uses_it_for_final_test(entry, capsys, epochs):
    # SGD moves the bias from 0 to 1, then 1.5. The validation optimum is epoch one.
    model = Bias()
    result = entry.train_model(model, loader([2]), loader([1]), loader([1]), nn.MSELoss(),
                               torch.optim.SGD(model.parameters(), lr=0.25),
                               num_epochs=epochs, early_stop_patience=1 if epochs > 2 else 5, device="cpu")
    best = torch.load("best_model.pth", map_location="cpu", weights_only=True)
    assert best["value"].item() == 1.0
    returned = result[0] if entry.__name__ == "main" else result
    torch.testing.assert_close(returned.value, best["value"])
    if entry.__name__ == "main2":
        assert "Final Test Loss: 0.0000" in capsys.readouterr().out


def test_final_plots_keep_distinct_sample_numbers_across_batches(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    import main

    samples = []
    monkeypatch.setattr(main, "plot_comparison_figure",
                        lambda inputs, targets, outputs, time, epoch, idx, mode: samples.append((time, idx)))
    dataset = TensorDataset(torch.zeros(3, 400),
                            torch.tensor([[0.], [0.], [3.]]).expand(-1, 40000), torch.arange(3))

    class Constant(Bias):
        def forward(self, fields, times):
            return super().forward(fields, times).expand(-1, 40000)

    main.test_model(Constant(), DataLoader(dataset, batch_size=2), nn.MSELoss())
    assert samples == [(0, 0), (1, 1), (2, 2)]
    assert "Test Loss: 3.0000" in capsys.readouterr().out


def test_empty_loader_has_a_clear_error():
    from modify_multi_attention.training.pressure import run_epoch

    with pytest.raises(ValueError, match="empty split"):
        run_epoch(Bias(), loader([]), nn.MSELoss(), "cpu")


def test_scheduler_accepts_current_pytorch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import main2

    monkeypatch.setattr(main2, "load_data", lambda path: (None, None, None))
    monkeypatch.setattr(main2, "TransformerFlowReconstructionModel", lambda **kwargs: Bias())
    schedulers = []
    monkeypatch.setattr(main2, "train_model", lambda *args, **kwargs: schedulers.append(kwargs["scheduler"]))
    main2.main()
    assert isinstance(schedulers[0], torch.optim.lr_scheduler.ReduceLROnPlateau)
