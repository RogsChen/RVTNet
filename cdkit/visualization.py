from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import savemat


def labels_to_grayscale(labels: np.ndarray) -> np.ndarray:
    """Display palette: 0=ignored gray, 1=unchanged black, 2=changed white."""
    labels = np.asarray(labels)
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError('Display labels must use 0=ignore, 1=unchanged, 2=changed')
    return np.where(labels == 0, 128, np.where(labels == 2, 255, 0)).astype(np.uint8)


def save_prediction(pred: np.ndarray, gt: np.ndarray, output_folder: Path):
    """Raw 0/1/2 labels plus black/white display maps and the upstream error colors."""
    output_folder.mkdir(parents=True, exist_ok=True)
    pred = pred.astype(np.uint8)
    gt = gt.astype(np.uint8)
    savemat(output_folder / 'pred.mat', {'pred': pred})
    savemat(output_folder / 'ground_truth.mat', {'gt': gt})
    # A label value of 1 or 2 is almost black in a raw uint8 PNG. The upstream
    # imshow(..., cmap='gray') normalizes the two classes to black and white.
    for labels, name in ((pred, 'pred.png'), (gt, 'ground_truth.png')):
        gray = labels_to_grayscale(np.where(gt == 0, 0, labels))
        Image.fromarray(gray).save(output_folder / name)
    rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
    rgb[(gt == 2) & (pred == 2)] = (255,255,255)   # TP white
    rgb[(gt == 1) & (pred == 1)] = (0,0,0)         # TN black
    rgb[(gt == 1) & (pred == 2)] = (255,0,0)       # FP red
    rgb[(gt == 2) & (pred == 1)] = (0,0,255)       # FN blue
    rgb[gt == 0] = (128,128,128)                  # background gray
    Image.fromarray(rgb).save(output_folder / 'error_map.png')
