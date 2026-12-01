from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

SPLIT_PROTOCOL = 'gldmamba_demopatch_v1'


@dataclass
class PixelSplit:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def make_split(gt: np.ndarray, seed: int, train_ratio: float, val_ratio: float,
               save_file: Path, reuse: bool = True) -> PixelSplit:
    """Reproduce demopatch.py's NumPy sampling, including train/validation order."""
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError('Invalid train/val ratios')
    save_file.parent.mkdir(parents=True, exist_ok=True)
    if reuse and save_file.is_file():
        with np.load(save_file) as loaded:
            if 'protocol' not in loaded or str(loaded['protocol'].item()) != SPLIT_PROTOCOL:
                raise ValueError(f'Legacy/incompatible split: {save_file}. Regenerate with reuse=False for {SPLIT_PROTOCOL}.')
            if int(loaded['seed']) != seed or not np.isclose(float(loaded['train_ratio']), train_ratio) or not np.isclose(float(loaded['val_ratio']), val_ratio):
                raise ValueError(f'Split metadata mismatch in {save_file}; remove it or adjust config')
            if not np.array_equal(loaded['gt'], gt):
                raise ValueError(f'Ground truth changed since split file {save_file} was saved')
            result = PixelSplit(*(loaded[k].astype(np.int64) for k in ('train','val','test')))
    else:
        labels = gt.reshape(-1)
        # Local RandomState matches np.random.seed(seed) + np.random.choice in
        # the original script without changing the model's global RNG state.
        rng = np.random.RandomState(seed)
        train_parts = []
        for cls in (1, 2):
            indices = np.flatnonzero(labels == cls)
            k = max(1, int(np.ceil(indices.size * train_ratio)))
            chosen = rng.choice(indices.size, size=min(k, indices.size), replace=False)
            train_parts.append(indices[chosen])
        train = np.concatenate(train_parts).astype(np.int64)
        candidates = np.setdiff1d(np.flatnonzero(labels != 0), train, assume_unique=True)
        n_val = int(val_ratio * int((labels != 0).sum()))
        if n_val > len(candidates):
            raise ValueError('Validation set larger than remaining candidates')
        chosen = rng.choice(candidates.size, size=n_val, replace=False)
        val = candidates[chosen].astype(np.int64)
        test = np.setdiff1d(candidates, val, assume_unique=True)
        result = PixelSplit(train=train, val=val, test=test)
        temporary = save_file.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, train=train, val=val, test=test, gt=gt,
                            seed=seed, train_ratio=train_ratio, val_ratio=val_ratio,
                            protocol=SPLIT_PROTOCOL)
        temporary.replace(save_file)
    a, b, c = (set(getattr(result, k).tolist()) for k in ('train','val','test'))
    valid = set(np.flatnonzero(gt.reshape(-1) != 0).tolist())
    if (a & b) or (a & c) or (b & c) or (a | b | c) != valid:
        raise AssertionError('Train/val/test indices overlap or do not cover all labeled pixels')
    if not a or not b or not c:
        raise ValueError('Train, val, and test must be non-empty')
    return result
