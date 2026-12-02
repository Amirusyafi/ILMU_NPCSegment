"""
Train a 3D U-Net for NPC segmentation on multiple patients.

Input : CT (HU) + PET (SUV) fused as a 2-channel volume.
Output: 3-class segmentation (0 background, 1 GTVp, 2 GTVn).

Train on all patients except VAL_PATIENT, which is held out to measure
how the model performs on data it has NEVER seen.

Run:    python train_multi.py
Output: npc_unet_multi.pt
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
DOWNLOADS = os.path.dirname(HERE)
PATIENTS = {
    "CHUM-001": os.path.join(HERE, "CHUM-001"),
    "CHUM-008": os.path.join(DOWNLOADS, "CHUM-008", "CHUM-008"),
    "CHUM-013": os.path.join(DOWNLOADS, "CHUM-013", "CHUM-013"),
}
VAL_PATIENT = "CHUM-008"          # held out - never seen in training
CKPT = os.path.join(HERE, "npc_unet_multi.pt")

PATCH = (64, 96, 96)
STEPS_PER_EPOCH = 300
EPOCHS = 30
BATCH = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- model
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
    """3-class U-Net. Skips = encoder inputs; up = ConvTranspose."""

    def __init__(self, cin=2, classes=3, base=16):
        super().__init__()
        ch = [cin, base, base * 2, base * 4, base * 8]
        self.down = nn.ModuleList([Block(ch[i], ch[i + 1]) for i in range(4)])
        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2)
                                 for i in range(4)])
        self.dec = nn.ModuleList([Block(ch[i] * 2, ch[i]) for i in range(4)])
        self.head = nn.Conv3d(ch[0], classes, 1)

    def forward(self, x):
        skips = []
        out = x
        for d in self.down:
            skips.append(out)
            out = d(out)
            out = self.pool(out)
        for i in range(3, -1, -1):
            out = self.up[i](out)
            out = torch.cat([out, skips[i]], dim=1)
            out = self.dec[i](out)
        return self.head(out)


# ---------------------------------------------------------------- data
def find_file(folder, mod):
    """Locate the CT/PT NIfTI in a patient folder (handles .nii/.nii.gz, nested dirs)."""
    for root, _, files in os.walk(folder):
        for f in files:
            lf = f.lower()
            if lf.startswith(os.path.basename(folder).lower().split("__")[0]) and \
               mod.lower() in lf and lf.endswith((".nii", ".nii.gz")) and "mask" not in lf:
                return os.path.join(root, f)
    raise FileNotFoundError(f"{mod} not found in {folder}")


def find_nifti(folder, mod):
    return nib.load(find_file(folder, mod))


def load_case(folder):
    """Returns (2, Z, Y, X) float32 volume + (3, Z, Y, X) one-hot-ish GT."""
    import glob

    files = glob.glob(os.path.join(folder, "**", "*.nii*"), recursive=True)
    # prefer .nii.gz over .nii (the flat .nii may be a folder or duplicate)
    files = sorted(files, key=lambda f: (not f.endswith(".gz"),
                                         os.path.isdir(f)))
    ct_f = next(f for f in files if "__ct" in os.path.basename(f).lower())
    pt_f = next(f for f in files if "__pt" in os.path.basename(f).lower())
    gt_f = next(f for f in files
                if os.path.basename(f).lower().startswith(os.path.basename(folder).lower())
                and "__ct" not in os.path.basename(f).lower()
                and "__pt" not in os.path.basename(f).lower())

    ct = (np.clip(np.asarray(nib.load(ct_f).dataobj, np.float32), -1024, 1000) / 1000.0).transpose(2, 1, 0)
    pt = (np.clip(np.asarray(nib.load(pt_f).dataobj, np.float32), 0, 20) / 20.0).transpose(2, 1, 0)
    gt = np.asarray(nib.load(gt_f).dataobj).transpose(2, 1, 0).astype(np.int64)
    gt[gt > 2] = 2

    vol = np.stack([ct, pt]).astype(np.float32)
    tgt = np.zeros((3,) + gt.shape, np.float32)      # one-hot 3-channel target
    for c in range(3):
        tgt[c][gt == c] = 1.0
    return vol, tgt, gt


class PatchDataset(Dataset):
    """Random patches across a list of patients, 50% centred on tumour."""

    def __init__(self, cases, steps):
        self.cases = cases
        self.steps = steps
        self.fg = [(i, np.argwhere(c[2] > 0)) for i, c in enumerate(cases)]

    def __len__(self):
        return self.steps

    def __getitem__(self, _):
        zz, yy, xx = PATCH
        # pick a patient, biased towards those with tumour voxels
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


def dice_loss(logit, target, eps=1.0):
    """Soft Dice over tumour classes (1 and 2), averaged."""
    p = torch.softmax(logit, 1)
    loss = 0.0
    for c in (1, 2):
        pc, tc = p[:, c], target[:, c]
        num = 2 * (pc * tc).sum() + eps
        den = pc.sum() + tc.sum() + eps
        loss += 1 - num / den
    return loss / 2


def dice_np(pred_cls, gt_cls):
    inter = float((pred_cls & gt_cls).sum())
    return 2 * inter / (max(int(pred_cls.sum()), 1) + max(int(gt_cls.sum()), 1))


@torch.no_grad()
def validate(model, val_vol, val_gt):
    """Sliding-window 3-class inference on the held-out patient."""
    zz, yy, xx = PATCH
    Z, Y, X = val_vol.shape[1:]
    prob = np.zeros((3, Z, Y, X), np.float32)
    cnt = np.zeros((Z, Y, X), np.float32)
    model.eval()
    for z0 in range(0, Z - zz + 1, 32):
        for y0 in range(0, Y - yy + 1, 48):
            for x0 in range(0, X - xx + 1, 48):
                t = torch.from_numpy(val_vol[None, :, z0:z0 + zz, y0:y0 + yy, x0:x0 + xx]).to(DEVICE)
                p = torch.softmax(model(t), 1)[0].cpu().numpy()
                prob[:, z0:z0 + zz, y0:y0 + yy, x0:x0 + xx] += p
                cnt[z0:z0 + zz, y0:y0 + yy, x0:x0 + xx] += 1
    prob /= np.maximum(cnt, 1)
    cls = np.argmax(prob, 0)
    scores = {"any": dice_np(cls > 0, val_gt > 0)}
    for c, name in ((1, "GTVp"), (2, "GTVn")):
        scores[name] = dice_np(cls == c, val_gt == c)
    return scores, prob


def main():
    print(f"device: {DEVICE}")
    print("loading patients...")
    all_cases = {}
    for name, folder in PATIENTS.items():
        vol, tgt, gt = load_case(folder)
        all_cases[name] = (vol, tgt, gt)
        print(f"  {name}: {vol.shape[1:]} GTVp {int((gt==1).sum())} GTVn {int((gt==2).sum())}")

    train_cases = [all_cases[k] for k in all_cases if k != VAL_PATIENT]
    val_case = all_cases[VAL_PATIENT]
    print(f"training on {[k for k in all_cases if k != VAL_PATIENT]}, holding out {VAL_PATIENT}")

    model = UNet3D().to(DEVICE)
    ds = PatchDataset(train_cases, STEPS_PER_EPOCH)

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
            loss = dice_loss(model(xs), ys)
            loss.backward()
            opt.step()
            tot += float(loss)
        sched.step()

        scores, _ = validate(model, val_case[0], val_case[2])
        combined = scores["any"]
        star = ""
        if combined > best:
            best = combined
            torch.save({"state_dict": model.state_dict(), "patch": PATCH,
                        "val_patient": VAL_PATIENT, "scores": scores}, CKPT)
            star = "  <- saved"
        print(f"epoch {ep:02d}/{EPOCHS}  loss {tot/len(dl):.3f}  "
              f"val[{VAL_PATIENT}] any {scores['any']:.3f} "
              f"GTVp {scores['GTVp']:.3f} GTVn {scores['GTVn']:.3f}  "
              f"({time.time()-t0:.0f}s){star}")

    print(f"best held-out 'any tumour' Dice: {best:.3f} -> {CKPT}")


if __name__ == "__main__":
    main()
