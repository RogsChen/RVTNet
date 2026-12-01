from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler

# File keys and temporal order follow GLDMamba-main/demopatch.py.
DATASETS = {
    'farmland': {
        't1': ('farm/farm06.mat', 'imgh'),
        't2': ('farm/farm07.mat', 'imghl'),
        'gt': ('farm/label.mat', 'label'),
        'gt_transform': 'add_one',
    },
    'hermiston': {
        't1': ('Hermiston/hermiston2004.mat', 'HypeRvieW'),
        't2': ('Hermiston/hermiston2007.mat', 'HypeRvieW'),
        'gt': ('Hermiston/label.mat', 'gt5clasesHermiston'),
        'gt_transform': 'positive_binary',
    },
    'river': {
        't1': ('River/river_after.mat', 'river_after'),
        't2': ('River/river_before.mat', 'river_before'),
        'gt': ('River/groundtruth.mat', 'lakelabel_v1'),
        'gt_transform': 'zero_255_binary',
    },
}


@dataclass
class HSIData:
    t1: np.ndarray  # float32 [H,W,C], separately standardized
    t2: np.ndarray
    gt: np.ndarray  # int64 [H,W] with 0=ignore, 1=unchanged, 2=changed

    @property
    def shape(self):
        return self.t1.shape


def _load_one(root: Path, item):
    relative_path, key = item
    path = root / relative_path
    if not path.is_file():
        raise FileNotFoundError(f'Missing dataset file: {path}\nPlace the .mat data under the configured data.root.')
    data = loadmat(str(path))
    if key not in data:
        raise KeyError(f"{path}: key {key!r} missing. Available: {[k for k in data if not k.startswith('__')]}")
    return np.asarray(data[key])


def _gt_transform(gt: np.ndarray, name: str):
    gt = np.asarray(gt)
    if gt.ndim != 2:
        raise ValueError(f'Ground truth must be [H,W], got {gt.shape}')
    if name == 'add_one':
        result = gt.astype(np.int64) + 1
    elif name in {'zero_255_binary', 'positive_binary'}:
        # Hermiston upstream: gt[gt > 1] = 1; gt = gt + 1.
        # River's uint8 0/255 conversion has the same binary result without overflow.
        result = (gt != 0).astype(np.int64) + 1
    elif name == 'binarize_gt1_add_one':
        result = (gt > 1).astype(np.int64) + 1
    elif name == 'already_1_2':
        result = gt.astype(np.int64)
    elif name == 'zero_ignore_1_2':
        result = gt.astype(np.int64)
    else:
        raise ValueError('Unsupported ground-truth transform: ' + name)
    if not set(np.unique(result)).issubset({0, 1, 2}):
        raise ValueError(f'Invalid mapped labels {np.unique(result)}. Set data.gt_transform correctly.')
    if not (result == 1).any() or not (result == 2).any():
        raise ValueError('Both changed and unchanged classes are needed.')
    return result


def standardize_each_time(image: np.ndarray) -> np.ndarray:
    h, w, c = image.shape
    # Fit on every image pixel, just as the original script does.
    return StandardScaler().fit_transform(image.reshape(-1, c)).reshape(h, w, c).astype(np.float32)


def load_dataset(root: Path, dataset_name: str, override: dict | None = None) -> HSIData:
    meta = dict(DATASETS[dataset_name])
    if override:
        meta.update(override)
    t1 = _load_one(root, meta['t1'])
    t2 = _load_one(root, meta['t2'])
    gt = _gt_transform(_load_one(root, meta['gt']), meta['gt_transform'])
    if t1.ndim != 3 or t2.ndim != 3 or t1.shape != t2.shape:
        raise ValueError(f'Image pair must share [H,W,C], got {t1.shape}, {t2.shape}')
    if t1.shape[:2] != gt.shape:
        raise ValueError(f'Spatial shapes inconsistent: data={t1.shape}, GT={gt.shape}')
    if not (np.isfinite(t1).all() and np.isfinite(t2).all()):
        raise ValueError('HSI inputs contain NaN or Inf')
    return HSIData(standardize_each_time(t1), standardize_each_time(t2), gt)
