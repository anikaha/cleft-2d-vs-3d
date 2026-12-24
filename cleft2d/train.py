"""Train the 2D U-Net with patient-level k-fold cross-validation.

Example (one dataset, all planes, all folds):
    python train.py --dataset dataset5 --images data/images --masks data/masks --out runs

Output per dataset/plane:
    runs/<dataset>/<plane>/splits.json        fold assignment (patient level)
    runs/<dataset>/<plane>/run_config.json    every setting + software versions
    runs/<dataset>/<plane>/fold_<k>/last.pt   model after the final epoch
    runs/<dataset>/<plane>/fold_<k>/best.pt   model with the highest validation Dice
    runs/<dataset>/<plane>/fold_<k>/log.csv   loss and Dice per epoch
An interrupted fold resumes from fold_<k>/checkpoint.pt when run again.
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from data import EpochSampler, SliceDataset, case_file, fold_assignment, load_image, load_mask, seed_everything
from inference import predict_volume
from losses import DiceBCELoss, dice3d
from model import UNet


def build(cfg, device):
    model = UNet(1, 1, tuple(cfg["features"]), cfg["dropout"]).to(device)
    if cfg["optimizer"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss = DiceBCELoss(cfg["loss_w_dice"], cfg["loss_w_bce"], cfg["bce_pos_weight"]).to(device)
    return model, opt, loss


@torch.no_grad()
def validate(model, loss_fn, cases, images, masks, axis, device, batch_size):
    """Validation loss (mean over slices) and 3D Dice per validation case."""
    model.eval()
    total, n, dices = 0.0, 0, {}
    for c in cases:
        lg = predict_volume(model, images[c], axis, device, batch_size, logits=True)
        L = np.moveaxis(lg, axis, 0)
        T = np.moveaxis(masks[c], axis, 0)
        for s in range(0, L.shape[0], batch_size):       # loss over the same batch size as training
            x = torch.from_numpy(np.ascontiguousarray(L[s:s + batch_size]))[:, None].to(device)
            t = torch.from_numpy(np.ascontiguousarray(T[s:s + batch_size])).float()[:, None].to(device)
            total += loss_fn(x, t).item() * x.shape[0]
            n += x.shape[0]
        dices[c] = dice3d(lg >= 0.0, masks[c])           # logit >= 0  <=>  probability >= 0.5
    return total / n, dices


def train_fold(fold, train_cases, val_cases, images, masks, axis, cfg, out, device):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists():
        print(f"  fold {fold}: already finished, skipped")
        return
    seed_everything(cfg["seed"] + fold)
    model, opt, loss_fn = build(cfg, device)
    ds = SliceDataset(train_cases, images, masks, axis, cfg["aug_prob"], seed=cfg["seed"] + fold)
    sampler = EpochSampler(len(ds), cfg["seed"] + fold)
    nw = cfg["num_workers"]
    dl = DataLoader(ds, batch_size=cfg["batch_size"], sampler=sampler, num_workers=nw,
                    persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None,
                    pin_memory=device.type == "cuda",
                    generator=torch.Generator().manual_seed(0))  # keeps the global RNG (dropout) untouched

    amp = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best = 0, -1.0
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():                                   # resume an interrupted fold
        s = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        start, best = s["epoch"] + 1, s["best"]
        torch.set_rng_state(s["torch_rng"])
        if s.get("cuda_rng") is not None and device.type == "cuda":
            torch.cuda.set_rng_state(s["cuda_rng"], device)
        print(f"  fold {fold}: resumed at epoch {start + 1}")

    log_path = out / "log.csv"
    if start > 0 and log_path.exists():                 # drop epochs that will be repeated
        rows = list(csv.reader(open(log_path)))
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) <= start])
    if start == 0:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_dice3d", "lr", "train_s", "val_s"])

    for epoch in range(start, cfg["epochs"]):
        t0 = time.time()
        sampler.set_epoch(epoch)
        model.train()
        run, nb = 0.0, 0
        for x, y, _, _ in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                l = loss_fn(model(x), y)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            run += l.item(); nb += 1
        t1 = time.time()
        last_epoch = epoch + 1 == cfg["epochs"]
        if (epoch + 1) % cfg["val_every"] == 0 or last_epoch:
            val_loss, dices = validate(model, loss_fn, val_cases, images, masks, axis, device, cfg["batch_size"])
            val_dice = float(np.mean(list(dices.values())))
            if val_dice > best:
                best = val_dice
                torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_dice": val_dice}, out / "best.pt")
        else:
            val_loss = val_dice = float("nan")
        t2 = time.time()
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, run / nb, val_loss, val_dice, opt.param_groups[0]["lr"],
                                    round(t1 - t0, 1), round(t2 - t1, 1)])
        print(f"  fold {fold} epoch {epoch + 1}/{cfg['epochs']}: train {run / nb:.4f} "
              f"val {val_loss:.4f} val Dice {val_dice:.4f} | train {t1 - t0:.0f} s, val {t2 - t1:.0f} s", flush=True)
        if (epoch + 1) % cfg["ckpt_every"] == 0 and not last_epoch:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "best": best,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, ckpt)

    torch.save({"model": model.state_dict(), "epoch": cfg["epochs"]}, out / "last.pt")
    ckpt.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    ap.add_argument("--plane", default="all", choices=["all"] + list(config.PLANES))
    ap.add_argument("--folds", type=int, nargs="*", help="fold numbers to run (default: all)")
    ap.add_argument("--images", required=True, help="folder with preprocessed patient<N>.nii.gz images")
    ap.add_argument("--masks", required=True, help="folder with ground-truth patient<N>.nii.gz masks")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--deterministic", action="store_true",
                    help="use deterministic cuDNN algorithms (slower, bit-for-bit reproducible)")
    # Speed settings: do not change the results (except which epoch best.pt comes from).
    ap.add_argument("--num-workers", type=int, help="data-loading processes (default: config)")
    ap.add_argument("--val-every", type=int)
    ap.add_argument("--ckpt-every", type=int)
    # Overrides for testing only. Do not use for the reported experiments.
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--features", type=int, nargs=4)
    a = ap.parse_args()

    cfg = dict(config.TRAIN)
    for k in ("epochs", "features", "num_workers", "val_every", "ckpt_every"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    device = torch.device(a.device)
    torch.backends.cudnn.benchmark = not a.deterministic   # fastest convolution algorithms
    if a.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)

    cases = config.DATASETS[a.dataset]
    overlap = set(cases) & set(config.TEST_CASES + config.ADDITIONAL_CASES)
    if overlap:
        sys.exit(f"test cases in training data: {sorted(overlap)}")
    print(f"Loading {len(cases)} cases of {a.dataset}")
    images = {c: load_image(case_file(a.images, c))[0] for c in cases}
    masks = {c: load_mask(case_file(a.masks, c)) for c in cases}
    splits = fold_assignment(cases, cfg["n_folds"], cfg["fold_seed"])

    planes = list(config.PLANES) if a.plane == "all" else [a.plane]
    for plane in planes:
        pdir = Path(a.out) / a.dataset / plane
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "splits.json").write_text(json.dumps(
            [{"fold": k, "train": tr, "val": va} for k, (tr, va) in enumerate(splits)], indent=1))
        (pdir / "run_config.json").write_text(json.dumps(dict(
            cfg, dataset=a.dataset, plane=plane, axis=config.PLANES[plane], deterministic=a.deterministic,
            python=platform.python_version(), torch=torch.__version__,
            cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None), indent=1))
        print(f"== {a.dataset} / {plane}")
        for k, (tr, va) in enumerate(splits):
            if a.folds is None or k in a.folds:
                train_fold(k, tr, va, images, masks, config.PLANES[plane], cfg, pdir / f"fold_{k}", device)


if __name__ == "__main__":
    main()
