"""
Binary multi-patient NPC training (2 patients train, 1 held out).

Proven configuration: single tumour channel (GTVp+GTVn merged), batch soft-Dice.
This is the same loss that reached Dice 0.46-0.55 in single-patient training;
the 3-class variant was unstable (GTVp collapsed to diffuse noise).

Run:    python train_binary.py
Output: npc_unet_multi.pt  (loaded by npc_segmentation_app.py)
"""
import os
import time

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import DataLoader, Dataset

import train_multi as tm

# reuse data loading from train_multi; replace the model head with binary
HERE = tm.HERE
PATIENTS = tm.PATIENTS
VAL_PATIENT = "CHUM-008"
CKPT = os.path.join(tm.HERE, "npc_unet_multi.pt")
PATCH = tm.PATCH
STEPS_PER_EPOCH = 300
EPOCHS = 30
BATCH = 2
DEVICE = tm.DEVICE


def load_case_binary(folder):
    vol, tgt, gt = tm.load_case(folder)
    gt_bin = (gt > 0).astype(np.int64)
    tgt_bin = np.zeros((1,) + gt.shape, np.float32)
    tgt_bin[0][gt_bin == 1] = 1.0
    return vol, tgt_bin, gt_bin


class BinaryPatchDataset(Dataset):
    def __init__(self, cases, steps):
        self.cases = cases
        self.steps = steps
        self.fg = [(i, np.argwhere(c[2] > 0)) for i, c in enumerate(cases)]

    def __len__(self):
        return self.steps

    def __getitem__(self, _):
        zz, yy, xx = PATCH
        ci, fg = self.fg[np.random.randint(len(self.fg))]
        vol, tgt, gt = self.cases[ci]
        Z, Y, X = gt.shape
        if len(fg) and np.random.rand() < 0.5:
            c = fg[np.random.randint(len(fg))]
            z0 = np.clip(c[0] - zz // 2, 0, Z - zz)
            y0 = np.clip(c[1] - yy // 2, 0, Y - yy)
            x0 = np.clip(c[2] - xx // 2, 0, X - xx)
        else:
            z0 = np.random.randint(0, Z - zz + 1)
            y0 = np.random.randint(0, Y - yy + 1)
            x0 = np.random.randint(0, X - xx + 1)
        v = vol[:, z0:z0 + zz, y0:y0 + yy, x0:x0 + xx].copy()
        g = tgt[:, z0:z0 + zz, y0:y0 + yy, x0:x0 + xx].copy()
        if np.random.rand() < 0.5:
            v, g = v[:, ::-1], g[:, ::-1]
        if np.random.rand() < 0.5:
            v, g = v[:, :, ::-1], g[:, :, ::-1]
        if np.random.rand() < 0.5:
            v = np.clip(v * np.random.uniform(0.85, 1.15)
                        + np.random.normal(0, 0.03, v.shape), 0, 2)
        return (torch.from_numpy(np.ascontiguousarray(v, np.float32)),
                torch.from_numpy(np.ascontiguousarray(g, np.float32)))


def binary_dice_loss(logit, target, eps=1.0):
    p = torch.sigmoid(logit[:, 0:1])
    num = 2 * (p * target).sum() + eps
    den = p.sum() + target.sum() + eps
    return 1 - num / den


@torch.no_grad()
def validate_binary(model, vol, gt):
    zz, yy, xx = PATCH
    Z, Y, X = vol.shape[1:]
    prob = np.zeros((Z, Y, X), np.float32)
    cnt = np.zeros((Z, Y, X), np.float32)
    model.eval()
    for z0 in range(0, Z - zz + 1, 32):
        for y0 in range(0, Y - yy + 1, 48):
            for x0 in range(0, X - xx + 1, 48):
                t = torch.from_numpy(vol[None, :, z0:z0 + zz, y0:y0 + yy, x0:x0 + xx]).to(DEVICE)
                p = torch.sigmoid(model(t))[0, 0].cpu().numpy()
                prob[z0:z0 + zz, y0:y0 + yy, x0:x0 + xx] += p
                cnt[z0:z0 + zz, y0:y0 + yy, x0:x0 + xx] += 1
    prob /= np.maximum(cnt, 1)
    m = prob > 0.5
    lab, n = ndi.label(m)
    if n:
        szs = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.nonzero(szs >= 100)[0])
    return tm.dice_np(m.astype(bool), gt.astype(bool)), prob


def main():
    print(f"device: {DEVICE} | binary multi-patient training")
    all_cases = {}
    for name, folder in PATIENTS.items():
        vol, tgt, gt = load_case_binary(folder)
        all_cases[name] = (vol, tgt, gt)
        print(f"  {name}: {vol.shape[1:]} tumour {int((gt==1).sum())}")

    train_cases = [all_cases[k] for k in all_cases if k != VAL_PATIENT]
    val_case = all_cases[VAL_PATIENT]
    print(f"training on {[k for k in all_cases if k != VAL_PATIENT]}, holding out {VAL_PATIENT}")

    model = tm.UNet3D(classes=1).to(DEVICE)
    ds = BinaryPatchDataset(train_cases, STEPS_PER_EPOCH)

    def collate(b):
        return torch.stack([x[0] for x in b]), torch.stack([x[1] for x in b])

    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best = 0.0
    for ep in range(1, EPOCHS + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for xs, ys in dl:
            xs, ys = xs.to(DEVICE), ys.to(DEVICE)
            opt.zero_grad()
            loss = binary_dice_loss(model(xs), ys)
            loss.backward()
            opt.step()
            tot += float(loss)
        sched.step()

        score, _ = validate_binary(model, val_case[0], val_case[2])
        star = ""
        if score > best:
            best = score
            torch.save({"state_dict": model.state_dict(), "patch": PATCH,
                        "classes": 1, "val_patient": VAL_PATIENT, "val_dice": score}, CKPT)
            star = "  <- saved"
        print(f"epoch {ep:02d}/{EPOCHS}  loss {tot/len(dl):.3f}  "
              f"val[{VAL_PATIENT}] dice {score:.3f}  ({time.time()-t0:.0f}s){star}", flush=True)

    print(f"best held-out dice: {best:.3f} -> {CKPT}", flush=True)


if __name__ == "__main__":
    main()
