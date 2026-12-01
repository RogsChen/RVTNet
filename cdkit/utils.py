from __future__ import annotations
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str):
    if name == 'auto':
        name = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA selected but not available')
    return device


def write_json(path: Path, content: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(content, f, ensure_ascii=False, indent=2)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]):
    keys = ('OA','Kappa','F1','P','R','train_seconds','test_seconds')
    return {k: {'mean': float(np.mean([r[k] for r in rows])),
                'std': float(np.std([r[k] for r in rows]))} for k in keys}
