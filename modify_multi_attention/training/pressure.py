"""Epoch accounting shared by the two pressure reconstruction scripts."""

import torch


def run_epoch(model, loader, criterion, device, *, optimizer=None, on_batch=None):
    """Return the sample mean, including a possibly shorter final batch."""
    training = optimizer is not None
    model.train(training)
    total = 0
    count = 0
    with torch.set_grad_enabled(training):
        for fields, targets, times in loader:
            fields, targets, times = fields.to(device), targets.to(device), times.to(device)
            if training:
                optimizer.zero_grad()
            predictions = model(fields, times)
            loss = criterion(predictions, targets)
            if training:
                loss.backward()
                optimizer.step()

            # Keep one detached scalar on device instead of synchronizing each batch.
            value = loss.detach()
            if value.dtype in (torch.float16, torch.bfloat16):
                value = value.float()
            size = len(fields)
            total = total + (value if getattr(criterion, "reduction", "mean") == "sum" else value * size)
            if on_batch is not None:
                on_batch(fields, targets, predictions, times, count)
            count += size

    if count == 0:
        raise ValueError("Cannot compute pressure loss for an empty split")
    return total.item() / count


def save_best(model, path):
    """Keep an independent CPU snapshot, including buffers, for this run only."""
    state = model.state_dict()
    for key, tensor in state.items():
        state[key] = tensor.to(device="cpu", copy=True)
    torch.save(state, path)
    return state
