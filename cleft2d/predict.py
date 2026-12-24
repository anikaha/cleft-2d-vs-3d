"""Predict with the trained 2D U-Nets and combine the planes.

Test mode: for each plane, the sigmoid probability maps of the five fold models are averaged and thresholded; the planes are then combined.
    python predict.py --mode test --dataset dataset5 --images data/images --runs runs --out preds

Out-of-fold (OOF) mode: every training case is predicted only by the fold model that did not see it during training (single model, no ensemble).
    python predict.py --mode oof --dataset dataset5 --images data/images --runs runs --out preds

Plane combination (binary masks of the three planes):
    major vote: cleft where at least two planes predict cleft
    union:      cleft where at least one plane predicts cleft

Output: preds/<mode>/<dataset>/<sagittal|coronal|axial|major|union>/case<N>.nii.gz
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

import config
from data import case_file, load_image
from inference import predict_volume
from model import UNet


def load_model(path, cfg, device):
    m = UNet(1, 1, tuple(cfg["features"]), cfg["dropout"]).to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    return m.eval()


def save_mask(mask, ref_img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), ref_img.affine, hdr), str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["test", "oof"])
    ap.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    ap.add_argument("--images", required=True)
    ap.add_argument("--runs", default="runs", help="output folder of train.py")
    ap.add_argument("--out", default="preds")
    ap.add_argument("--cases", type=int, nargs="*", help="test mode: cases to predict (default: main and additional test cases)")
    ap.add_argument("--select", choices=["last", "best"], help="default: config.TRAIN['select']")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    runs = Path(a.runs) / a.dataset
    out = Path(a.out) / a.mode / a.dataset
    binaries = {}                                       # (plane, case) -> binary mask
    refs = {}

    for plane, axis in config.PLANES.items():
        pdir = runs / plane
        cfg = json.loads((pdir / "run_config.json").read_text())
        select = a.select or cfg["select"]
        splits = json.loads((pdir / "splits.json").read_text())
        models = [load_model(pdir / f"fold_{s['fold']}" / f"{select}.pt", cfg, device) for s in splits]

        if a.mode == "test":
            cases = a.cases or (config.TEST_CASES + config.ADDITIONAL_CASES)
            leak = set(cases) & set(config.DATASETS[a.dataset])
            assert not leak, f"cases {sorted(leak)} were used for training"
            jobs = [(c, models) for c in cases]               # 5-fold ensemble
        else:
            jobs = [(c, [models[s["fold"]]]) for s in splits for c in s["val"]]   # model that never saw c

        for case, ms in jobs:
            vol, ref = load_image(case_file(a.images, case))
            refs[case] = ref
            prob = np.mean([predict_volume(m, vol, axis, device, cfg["batch_size"]) for m in ms], axis=0)
            binaries[(plane, case)] = prob >= cfg["threshold"]
            save_mask(binaries[(plane, case)], ref, out / plane / f"case{case}.nii.gz")
            print(f"{a.mode} {a.dataset} {plane} case{case}: {len(ms)} model(s)", flush=True)

    for case in sorted(refs):
        votes = sum(binaries[(p, case)].astype(np.uint8) for p in config.PLANES)
        save_mask(votes >= 2, refs[case], out / "major" / f"case{case}.nii.gz")
        save_mask(votes >= 1, refs[case], out / "union" / f"case{case}.nii.gz")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
