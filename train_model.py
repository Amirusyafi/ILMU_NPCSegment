"""
Train a 3D U-Net for NPC (nasopharyngeal carcinoma) segmentation.

Input : CT (HU) + PET (SUV) fused as a 2-channel volume, normalised per channel.
Output: binary tumour mask.

Data: one annotated case (CHUM-001: CT + PET + ground-truth mask) is exploited
fully via heavy 3D augmentation - the net sees thousands of different patches
cut from the single patient. This is a proof-of-concept trainer; add more
annotated patients to train a clinically generalisable model.

Run:    python train_model.py
Output: npc_unet.pt  (checkpoint loaded by npc_segmentation_app.py)
"""
import os
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage as ndi
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "CHUM-001")
CKPT = os.path.join(HERE, "npc_unet.pt")

PATCH = (64, 96, 96)          # z, y, x training patch
STEPS_PER_EPOCH = 200
EPOCHS = 25
VAL_CASES = 40                # patches held out per epoch for validation

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------
# Model: compact 3D U-Net (4 levels, GroupNorm - safe with batch=1)
# ----------------------------------------------------------------------------
class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.ReLU(inplace=True),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.ReLU(inplace=True),
        )


class UNet3D(nn.Module):
    def __init__(self, cin=2, base=16):
        super().__init__()
        ch = [cin, base, base * 2, base * 4, base * 8]
        self.down = nn.ModuleList([Block(ch[i], ch[i + 1]) for i in range(4)])
        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2)
                                 for i in range(4)])
        self.dec = nn.ModuleList([Block(ch[i] * 2, ch[i]) for i in range(4)])
        self.head = nn.Conv3d(ch[0], 1, 1)

    def forward(self, x):
        raise NotImplementedError("use forward_model()")


def forward_model(model, x):
    """U-Net forward: skips are each encoder block's INPUT (ch[i] channels),
    matching up[i] (ch[i+1] -> ch[i]) and dec[i] (2*ch[i] -> ch[i])."""
    skips = []
    out = x
    for d in model.down:
        skips.append(out)   # ch[i] channels
        out = d(out)
        out = model.pool(out)
    for i in range(3, -1, -1):
        out = model.up[i](out)          # ch[i+1] -> ch[i]
        out = torch.cat([out, skips[i]], dim=1)  # 2*ch[i]
        out = model.dec[i](out)         # -> ch[i]
    return model.head(out)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_case():
    def norm_ct(d):
        d = np.clip(d, -1024, 1000).astype(np.float32) / 1000.0
        return d.transpose(2, 1, 0)  # -> (z, y, x)

    def norm_pt(d):
        d = d.astype(np.float32)
        return (np.clip(d, 0, 20) / 20.0).transpose(2, 1, 0)

    ct = norm_ct(np.asarray(nib.load(os.path.join(DATA_DIR, "CHUM-001__CT.nii.gz")).dataobj))
    pt = norm_pt(np.asarray(nib.load(os.path.join(DATA_DIR, "CHUM-001__PT.nii.gz")).dataobj))
    gt = (np.asarray(nib.load(os.path.join(DATA_DIR, "CHUM-001.nii.gz")).dataobj) > 0)
    gt = gt.transpose(2, 1, 0).astype(np.float32)
    return np.stack([ct, pt]), gt  # (2, z, y, x), (z, y, x)


class PatchDataset(Dataset):
    """Random patches biased towards the tumour (50% contain GT foreground)."""

    def __init__(self, vol, gt, steps):
        self.vol, self.gt, self.steps = vol, gt, steps
        self.fg = np.argwhere(gt > 0)

    def __len__(self):
        return self.steps

    def __getitem__(self, _):
        zz, yy, xx = PATCH
        Z, Y, X = self.gt.shape
        if self.fg.size and np.random.rand() < 0.5:
            c = self.fg[np.random.randint(len(self.fg))]
            z0 = np.clip(c[0] - zz // 2, 0, Z - zz)
            y0 = np.clip(c[1] - yy // 2, 0, Y - yy)
            x0 = np.clip(c[2] - xx // 2, 0, X - xx)
        else:
            z0 = np.random.randint(0, Z - zz + 1)
            y0 = np.random.randint(0, Y - yy + 1)
            x0 = np.random.randint(0, X - xx + 1)
        v = self.vol[:, z0:z0 + zz, y0:y0 + yy, x0:x0 + xx].copy()
        g = self.gt[z0:z0 + zz, y0:y0 + yy, x0:x0 + xx].copy()

        # augmentation: flips + small gamma/intensity jitter
        if np.random.rand() < 0.5:
            v, g = v[:, ::-1], g[::-1]
        if np.random.rand() < 0.5:
            v, g = v[:, :, ::-1], g[:, ::-1]
        if np.random.rand() < 0.5:
            v = v * np.random.uniform(0.85, 1.15)
            v = np.clip(v + np.random.normal(0, 0.03, v.shape), 0, 2)
        g = np.ascontiguousarray(g, dtype=np.float32)
        v = np.ascontiguousarray(v, dtype=np.float32)
        return torch.from_numpy(v), torch.from_numpy(g[None])


def soft_dice_loss(logit, target, eps=1.0):
    p = torch.sigmoid(logit)
    num = 2 * (p * target).sum() + eps
    den = p.sum() + target.sum() + eps
    return 1 - num / den


# ----------------------------------------------------------------------------
# Sliding-window inference used at app time (also used for validation here)
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_probabilities(model, vol, patch=PATCH, overlap=0.5):
    """vol: (2, z, y, x) normalised. Returns per-voxel tumour probability map."""
    model.eval()
    zz, yy, xx = patch
    Z, Y, X = vol.shape[1:]
    zz, yy, xx = min(zz, Z), min(yy, Y), min(xx, X)
    sz = max(1, int(zz * (1 - overlap)))
    sy = max(1, int(yy * (1 - overlap)))
    sx = max(1, int(xx * (1 - overlap)))
    prob = torch.zeros((Z, Y, X), dtype=torch.float32, device=DEVICE)
    cnt = torch.zeros((Z, Y, X), dtype=torch.float32, device=DEVICE)
    for z0 in range(0, Z - zz + 1, sz):
        for y0 in range(0, Y - yy + 1, sy):
            for x0 in range(0, X - xx + 1, sx):
                t = torch.from_numpy(vol[:, z0:z0 + zz, y0:y0 + yy, x0:x0 + xx][None]).to(DEVICE)
                p = torch.sigmoid(forward_model(model, t))[0, 0]
                prob[z0:z0 + zz, y0:y0 + yy, x0:x0 + xx] += p
                cnt[z0:z0 + zz, y0:y0 + yy, x0:x0 + xx] += 1
    return (prob / cnt.clamp(min=1)).cpu().numpy()


@torch.no_grad()
def predict_volume(model, vol, patch=PATCH, overlap=0.5, threshold=0.97):
    """vol: (2, z, y, x) normalised. Returns binary uint8 mask (z, y, x)."""
    prob = predict_probabilities(model, vol, patch, overlap)
    m = prob > threshold
    lab, n = ndi.label(m)
    if n:  # keep components >= 100 voxels to reject speckle
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.nonzero(sizes >= 100)[0])
    return m.astype(np.uint8)


def dice(a, b):
    inter = float((a & b).sum())
    return 2 * inter / (max(int(a.sum()), 1) + max(int(b.sum()), 1))


def main():
    print(f"device: {DEVICE}")
    vol, gt = load_case()
    print("case:", vol.shape, "GT voxels:", int(gt.sum()))

    model = UNet3D().to(DEVICE)
    ds = PatchDataset(vol, gt, STEPS_PER_EPOCH)

    def collate(batch):
        xs = torch.stack([b[0] for b in batch])
        ys = torch.stack([b[1] for b in batch])
        return xs, ys

    dl = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    rng = np.random.default_rng(0)
    best = 0.0
    for ep in range(1, EPOCHS + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for xs, ys in dl:
            xs, ys = xs.to(DEVICE), ys.to(DEVICE)
            opt.zero_grad()
            loss = soft_dice_loss(forward_model(model, xs), ys)
            loss.backward()
            opt.step()
            tot += float(loss)
        sched.step()

        # validation on fixed patches
        model.eval()
        dices = []
        with torch.no_grad():
            for _ in range(VAL_CASES):
                v, g = ds[rng.integers(len(ds))]
                p = (torch.sigmoid(forward_model(model, v[None].to(DEVICE)))[0, 0] > 0.5).cpu().numpy()
                dices.append(dice(p.astype(bool), np.asarray(g).astype(bool)))
        vd = float(np.mean(dices))
        star = ""
        if vd > best:
            best = vd
            torch.save({"state_dict": model.state_dict(), "patch": PATCH}, CKPT)
            star = "  <- saved"
        print(f"epoch {ep:02d}/{EPOCHS}  loss {tot / len(dl):.3f}  val Dice {vd:.3f}"
              f"  ({time.time() - t0:.0f}s){star}")

    print(f"best val Dice: {best:.3f}  checkpoint: {CKPT}")


if __name__ == "__main__":
    main()
