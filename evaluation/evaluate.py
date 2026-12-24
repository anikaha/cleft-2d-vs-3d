"""Segmentation and volume-agreement analysis.

Compares predicted masks with the ground truth and writes per-case, per-cleft,
summary and paired-comparison tables, plus Bland-Altman plots.

Layout of the predictions (one folder per dataset and approach; any file name
that ends in the case number, e.g. case7.nii.gz or unibi_all_paper_007.nii.gz):

    <pred-root>/<dataset>/<approach>/<file>.nii.gz
    e.g. preds/test/dataset5/axial/case7.nii.gz
         preds/test/dataset5/nnUNet/case7.nii.gz

Usage:
    python evaluate.py --gt gt_folder --pred-root preds/test --meta metadata.csv --out results/test
    python evaluate.py --gt gt_folder --pred-root preds/oof  --meta metadata.csv --out results/oof

Metrics per case
    DSC                       2|A n B| / (|A| + |B|)
    volume (mm3)              foreground voxels x voxel volume (any label > 0)
    difference                predicted - ground truth (mm3)
    relative difference (%)   100 x (predicted - ground truth) / ground truth
    HD95, ASSD (mm)           95th-percentile Hausdorff and average symmetric surface distance
Per cleft (bilateral cases): every voxel is assigned to the nearest ground-truth
cleft, and DSC, volumes and recall (share of that cleft covered) are computed per cleft.
Ground-truth islands smaller than 5% of the largest are ignored as specks; a bilateral
case whose clefts form one connected region is reported as one 'combined' region.
Summary per model: mean, SD and bootstrap 95% CI of DSC and absolute relative error;
Bland-Altman bias and 95% limits of agreement; ICC(2,1) with 95% CI (McGraw & Wong 1996).
Paired comparisons: Wilcoxon signed-rank test on the cases both models predicted,
Holm-adjusted per metric.
"""
import argparse
import re
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats

CONN = np.ones((3, 3, 3), bool)


# ---------------------------------------------------------------- helpers
def case_number(path):
    m = re.findall(r"\d+", Path(path).name.split(".")[0])
    return int(m[-1]) if m else None


def load(path):
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj) > 0, img


def crop_box(*masks, margin=10):
    union = np.zeros(masks[0].shape, bool)
    for m in masks:
        union |= m
    if not union.any():
        return tuple(slice(0, s) for s in union.shape)
    idx = np.argwhere(union)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, union.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def surface_distances(a, b, spacing):
    if not a.any() or not b.any():
        return np.nan, np.nan
    sa = a & ~ndi.binary_erosion(a, CONN, border_value=0)
    sb = b & ~ndi.binary_erosion(b, CONN, border_value=0)
    da = ndi.distance_transform_edt(~sb, sampling=spacing)[sa]
    db = ndi.distance_transform_edt(~sa, sampling=spacing)[sb]
    d = np.concatenate([da, db])
    return float(np.percentile(d, 95)), float(d.mean())


def cleft_regions(gt, n_clefts, spacing, direction, min_share=0.05):
    lab, n = ndi.label(gt, CONN)
    if n == 0:
        return None, [], 0
    sizes = ndi.sum(gt, lab, range(1, n + 1))
    real = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= min_share * sizes.max()]
    keep = real[:n_clefts]
    seeds = np.zeros(gt.shape, np.int16)
    for i, k in enumerate(keep, 1):
        seeds[lab == k] = i
    _, ind = ndi.distance_transform_edt(seeds == 0, sampling=spacing, return_indices=True)
    if len(keep) == 1:
        sides = ["combined" if n_clefts == 2 else "single"]
    else:
        x = [(direction @ np.argwhere(seeds == i).mean(0))[0] for i in (1, 2)]   # RAS: larger x = right
        sides = ["right", "left"] if x[0] > x[1] else ["left", "right"]
    return seeds[tuple(ind)], sides, len(real)


def icc_2_1(x, y, alpha=0.05):
    Y = np.column_stack([x, y]).astype(float)
    n, k = Y.shape
    if n < 3:
        return (np.nan,) * 3
    g = Y.mean()
    ssr = k * ((Y.mean(1) - g) ** 2).sum()
    ssc = n * ((Y.mean(0) - g) ** 2).sum()
    sse = ((Y - g) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    Fj = msc / mse
    vn = (k - 1) * (n - 1) * (k * icc * Fj + n * (1 + (k - 1) * icc) - k * icc) ** 2
    vd = (n - 1) * k ** 2 * icc ** 2 * Fj ** 2 + (n * (1 + (k - 1) * icc) - k * icc) ** 2
    v = vn / vd
    FL = stats.f.ppf(1 - alpha / 2, n - 1, v)
    FU = stats.f.ppf(1 - alpha / 2, v, n - 1)
    lo = n * (msr - FL * mse) / (FL * (k * msc + (k * n - k - n) * mse) + n * msr)
    hi = n * (FU * msr - mse) / (k * msc + (k * n - k - n) * mse + n * FU * msr)
    return icc, lo, hi


def boot_ci(values, n_boot=10000, seed=0):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    order = np.argsort(p[ok])
    m = ok.sum()
    adj = np.maximum.accumulate((m - np.arange(m)) * p[ok][order])
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


# ---------------------------------------------------------------- evaluation
def cleft_types(meta_path, cases):
    if meta_path:
        m = pd.read_csv(meta_path)
        bil = pd.to_numeric(m["Bilateral"], errors="coerce") == 1
        return {int(c): ("bilateral" if b else "unilateral") for c, b in zip(m["No"], bil)}
    print("No --meta given: cleft type unknown; per-cleft analysis treats every case as one cleft")
    return {c: "unknown" for c in cases}


def evaluate_case(gt, pred, spacing, ctype, direction, surface=True):
    box = crop_box(gt, pred)
    g, p = gt[box], pred[box]
    vox = float(np.prod(spacing))
    v_gt, v_pr = g.sum() * vox, p.sum() * vox
    row = dict(dsc=dice(g, p), gt_mm3=v_gt, pred_mm3=v_pr, diff_mm3=v_pr - v_gt,
               abs_diff_mm3=abs(v_pr - v_gt),
               rel_diff_pct=100 * (v_pr - v_gt) / v_gt if v_gt else np.nan,
               n_pred_components=ndi.label(p, CONN)[1])
    row["abs_rel_diff_pct"] = abs(row["rel_diff_pct"])
    if surface:
        row["hd95_mm"], row["assd_mm"] = surface_distances(g, p, spacing)

    clefts = []
    n_clefts = 2 if ctype == "bilateral" else 1
    regions, sides, n_islands = cleft_regions(g, n_clefts, spacing, direction)
    row["gt_islands"] = n_islands
    for i, side in enumerate(sides, 1):
        r = regions == i
        gi, pi = g & r, p & r
        clefts.append(dict(cleft=side, gt_mm3=gi.sum() * vox, pred_mm3=pi.sum() * vox,
                           dsc=dice(gi, pi), recall=(gi & pi).sum() / gi.sum() if gi.any() else np.nan))
    return row, clefts


def summarize(df, keys):
    rows = []
    for key, d in df.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        diff = d.diff_mm3.to_numpy()
        sd = diff.std(ddof=1) if len(d) > 1 else np.nan
        icc, lo, hi = icc_2_1(d.gt_mm3, d.pred_mm3)
        dlo, dhi = boot_ci(d.dsc)
        elo, ehi = boot_ci(d.abs_rel_diff_pct)
        row = dict(zip(keys, key))
        row.update(n=len(d),
                   dsc_mean=d.dsc.mean(), dsc_sd=d.dsc.std(ddof=1), dsc_ci_lo=dlo, dsc_ci_hi=dhi,
                   dsc_median=d.dsc.median(),
                   gt_mean_mm3=d.gt_mm3.mean(), pred_mean_mm3=d.pred_mm3.mean(),
                   bias_mm3=diff.mean(), sd_diff_mm3=sd,
                   loa_lo_mm3=diff.mean() - 1.96 * sd, loa_hi_mm3=diff.mean() + 1.96 * sd,
                   mae_mm3=d.abs_diff_mm3.mean(), mean_rel_diff_pct=d.rel_diff_pct.mean(),
                   mape_pct=d.abs_rel_diff_pct.mean(), mape_ci_lo=elo, mape_ci_hi=ehi,
                   icc=icc, icc_ci_lo=lo, icc_ci_hi=hi)
        if "hd95_mm" in d:
            row.update(hd95_mean_mm=d.hd95_mm.mean(), assd_mean_mm=d.assd_mm.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def compare(df, pairs):
    rows = []
    for (da, aa), (db, ab) in pairs:
        A = df[(df.dataset == da) & (df.approach == aa)].set_index("case")
        B = df[(df.dataset == db) & (df.approach == ab)].set_index("case")
        common = A.index.intersection(B.index)
        for metric in ("dsc", "abs_rel_diff_pct"):
            d = (A.loc[common, metric] - B.loc[common, metric]).to_numpy()
            p = stats.wilcoxon(d).pvalue if len(d) >= 2 and np.any(d != 0) else np.nan
            lo, hi = boot_ci(d)
            rows.append(dict(model_a=f"{da}/{aa}", model_b=f"{db}/{ab}", metric=metric, n=len(common),
                             mean_a=A.loc[common, metric].mean(), mean_b=B.loc[common, metric].mean(),
                             mean_diff=d.mean(), diff_ci_lo=lo, diff_ci_hi=hi, median_diff=np.median(d),
                             a_better_in=int(((d > 0) if metric == "dsc" else (d < 0)).sum()),
                             p_wilcoxon=p))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = np.nan
        for metric, idx in out.groupby("metric").groups.items():
            out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_wilcoxon"])
    return out


def bland_altman(df, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    for (ds, ap), d in df.groupby(["dataset", "approach"]):
        mean = (d.gt_mm3 + d.pred_mm3) / 2
        diff = d.diff_mm3
        bias, sd = diff.mean(), diff.std(ddof=1)
        fig, ax = plt.subplots(figsize=(5, 4))
        for t, mk in (("bilateral", "o"), ("unilateral", "s"), ("unknown", "^")):
            s = d.cleft_type == t
            if s.any():
                ax.scatter(mean[s], diff[s], marker=mk, label=t, color="#333333" if t != "unilateral" else "#888888")
        if len(d) <= 12:                                  # label the cases of a small test set
            for c, xm, yd in zip(d.case, mean, diff):
                ax.annotate(f"P{c}", (xm, yd), textcoords="offset points", xytext=(4, 3), fontsize=7)
        for y, ls in ((bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")):
            ax.axhline(y, color="#555555", ls=ls, lw=1)
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        ax.set_xlabel("Mean of predicted and manual volume (mm³)")
        ax.set_ylabel("Predicted − manual volume (mm³)")
        ax.set_title(f"{ds} – {ap}: bias {bias:.0f} mm³, LoA {bias - 1.96 * sd:.0f} to {bias + 1.96 * sd:.0f}",
                     fontsize=9)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"bland_altman_{ds}_{ap}.png", dpi=300)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="folder with ground-truth masks")
    ap.add_argument("--pred-root", required=True, help="folder with <dataset>/<approach>/ prediction folders")
    ap.add_argument("--meta", help="metadata CSV with columns No and Bilateral (for the cleft type)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"),
                    help="extra paired comparison, e.g. --compare dataset5/nnUNet dataset1/nnUNet")
    ap.add_argument("--reference", default="nnUNet",
                    help="within each dataset, every approach is compared with this one (default nnUNet)")
    ap.add_argument("--no-surface", action="store_true", help="skip HD95/ASSD (faster)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()

    gt_files = {case_number(f): f for f in Path(a.gt).glob("*.nii*")}
    models = sorted(p for p in Path(a.pred_root).glob("*/*") if p.is_dir() and any(p.glob("*.nii*")))
    if not models:
        raise SystemExit(f"no <dataset>/<approach>/ folders with NIfTI files under {a.pred_root}")
    types = cleft_types(a.meta, gt_files)

    rows, cleft_rows, gt_cache = [], [], {}
    for mdir in models:
        dataset, approach = mdir.parent.name, mdir.name
        for f in sorted(mdir.glob("*.nii*"), key=case_number):
            c = case_number(f)
            if c not in gt_files:
                print(f"  no ground truth for {f.name}, skipped")
                continue
            if c not in gt_cache:
                gt_cache[c] = load(gt_files[c])
            gt, gimg = gt_cache[c]
            pred, pimg = load(f)
            if pred.shape != gt.shape:
                print(f"  {dataset}/{approach} case {c}: shape {pred.shape} vs GT {gt.shape}, skipped")
                continue
            if not np.allclose(pimg.affine, gimg.affine, atol=1e-3):
                print(f"  warning: {dataset}/{approach} case {c}: affine differs from the ground truth")
            spacing = tuple(float(z) for z in gimg.header.get_zooms()[:3])
            ctype = types.get(c, "unknown")
            row, clefts = evaluate_case(gt, pred, spacing, ctype, gimg.affine[:3, :3], surface=not a.no_surface)
            base = dict(dataset=dataset, approach=approach, case=c, cleft_type=ctype)
            rows.append({**base, **row})
            cleft_rows += [{**base, **cl} for cl in clefts]
        print(f"{dataset}/{approach}: {sum(r['dataset'] == dataset and r['approach'] == approach for r in rows)} cases")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values(["dataset", "approach", "case"])
    df.to_csv(out / "per_case.csv", index=False)
    pd.DataFrame(cleft_rows).to_csv(out / "per_cleft.csv", index=False)
    summary = summarize(df, ["dataset", "approach"])
    summary.to_csv(out / "summary.csv", index=False)
    summarize(df, ["dataset", "approach", "cleft_type"]).to_csv(out / "summary_by_cleft_type.csv", index=False)

    pairs = []
    for ds in df.dataset.unique():
        approaches = df[df.dataset == ds].approach.unique()
        if a.reference in approaches:
            pairs += [((ds, a.reference), (ds, x)) for x in approaches if x != a.reference]
    for A, B in a.compare or []:
        pairs.append((tuple(A.split("/")), tuple(B.split("/"))))
    comp = compare(df, pairs)
    comp.to_csv(out / "comparisons.csv", index=False)

    if not a.no_plots:
        bland_altman(df, out / "bland_altman")

    pd.set_option("display.width", 200)
    cols = ["dataset", "approach", "n", "dsc_mean", "dsc_sd", "bias_mm3", "mape_pct", "icc", "icc_ci_lo", "icc_ci_hi"]
    print("\n" + summary[cols].round(3).to_string(index=False))
    if len(comp):
        print("\n" + comp[["model_a", "model_b", "metric", "n", "mean_diff", "p_wilcoxon", "p_holm"]]
              .round(4).to_string(index=False))
    print(f"\nWrote {out}/per_case.csv, per_cleft.csv, summary.csv, summary_by_cleft_type.csv, comparisons.csv"
          + ("" if a.no_plots else ", bland_altman/"))


if __name__ == "__main__":
    main()
