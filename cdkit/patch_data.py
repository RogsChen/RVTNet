from __future__ import annotations
import numpy as np
from torch.utils.data import Dataset
import torch


class PatchDataset(Dataset):
    """Reflection padding, centered patch, and integer labels 0/1 as in upstream."""
    def __init__(self, x1: np.ndarray, x2: np.ndarray, gt: np.ndarray,
                 indices: np.ndarray, patch_size: int):
        if patch_size <= 0 or patch_size % 2 != 1:
            raise ValueError('patch_size must be a positive odd integer')
        self.h, self.w, self.c = x1.shape
        self.patch_size = patch_size
        self.pad = patch_size // 2
        self.x1 = np.pad(x1, ((self.pad,self.pad),(self.pad,self.pad),(0,0)), mode='reflect')
        self.x2 = np.pad(x2, ((self.pad,self.pad),(self.pad,self.pad),(0,0)), mode='reflect')
        self.gt = gt.reshape(-1)
        self.indices = np.asarray(indices, dtype=np.int64)
        if np.any(self.gt[self.indices] == 0):
            raise ValueError('Training/validation patches cannot have background labels')

    def __len__(self):
        return self.indices.size

    def __getitem__(self, i):
        idx = int(self.indices[i]); r,c = divmod(idx, self.w)
        p = self.pad; k = self.patch_size
        x1 = self.x1[r:r+k, c:c+k, :].transpose(2,0,1).copy()
        x2 = self.x2[r:r+k, c:c+k, :].transpose(2,0,1).copy()
        return torch.from_numpy(x1), torch.from_numpy(x2), torch.tensor(int(self.gt[idx]-1),dtype=torch.long)


@torch.no_grad()
def full_map_patches(model, image1, image2, gt, patch_size, infer_batch, device, output_type):
    """Inference on full spatial domain; caller masks background for visualization."""
    h,w,c = image1.shape
    indices = np.arange(h*w, dtype=np.int64)
    dataset = PatchDataset(image1, image2, np.where(gt == 0, 1, gt), indices, patch_size)
    loader = torch.utils.data.DataLoader(dataset, batch_size=infer_batch, shuffle=False, num_workers=0)
    preds=[]
    model.eval()
    for x1,x2,_ in loader:
        out = model(x1.to(device), x2.to(device))
        if out.ndim != 2 or out.shape[1] != 2:
            raise ValueError(f'Patch model must emit [B,2], got {out.shape}')
        preds.append((out.argmax(1).cpu().numpy() + 1).astype(np.uint8))
    pred = np.concatenate(preds).reshape(h,w)
    pred[gt == 0] = 0
    return pred
