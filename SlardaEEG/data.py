"""Tensor loading helpers for the EEG-only SLARDA experiment."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


def load_split(data_dir, split, domain):
    path = Path(data_dir) / "EEG" / f"{split}_{domain}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing processed split: {path}")
    payload = torch.load(path, map_location="cpu")
    samples = payload["samples"].float().contiguous()
    labels = payload["labels"].long().reshape(-1).contiguous()
    if samples.ndim != 3 or tuple(samples.shape[1:]) != (1, 3000):
        raise ValueError(f"{path}: expected samples [N,1,3000], got {tuple(samples.shape)}")
    if samples.shape[0] != labels.numel():
        raise ValueError(f"{path}: sample and label counts differ")
    # Check in chunks so validation does not allocate a full-size boolean mask
    # for the multi-gigabyte Sleep Cassette training tensor.
    if any(not torch.isfinite(samples[start:start + 1024]).all()
           for start in range(0, samples.shape[0], 1024)):
        raise ValueError(f"{path}: samples contain NaN or Inf")
    if labels.numel() and (labels.min() < 0 or labels.max() > 4):
        raise ValueError(f"{path}: labels must be integers from 0 through 4")
    return samples, labels


def make_loader(samples, labels=None, batch_size=64, shuffle=False, drop_last=False):
    tensors = (samples,) if labels is None else (samples, labels)
    return DataLoader(
        TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle,
        drop_last=drop_last, num_workers=0, pin_memory=torch.cuda.is_available(),
    )
