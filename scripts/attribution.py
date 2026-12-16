"""Task 2: attribution maps (Grad-CAM and integrated gradients) vs slice position, on HELD-OUT subjects.

For every fold model of a run trained with save_checkpoints: true, take the test subjects of that fold (never seen
in training), their mpr-1 scan of session MR1, every `--step`-th slice, and compute
* Grad-CAM for the CDR >= 0.5 logit on the last ResNet block (coarse, 4 x 4 cells at 128 px);
* integrated gradients (IG) from a black image, `--ig-steps` steps, absolute value summed over the path.
Per slice bin it saves the mean maps (CDR >= 0.5 and CDR 0 subjects separately) and the share of attribution that
falls in the background, in the outer rim of the head (scalp/skull) and inside it.

Attribution maps are qualitative. Means across subjects assume the heads are roughly aligned; check the mean images.

Usage:
    python scripts/attribution.py --run results/resnet18_subject_level_binary_s0_ckpt --tag subject_level_s0
Writes results/attribution/<tag>_maps.png, <tag>_regions.csv and <tag>.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.slice_position import bin_slices  # noqa: E402
from src.train import build_model, to_input  # noqa: E402


def head_regions(img: np.ndarray, rim_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Head mask (thresholded, filled, largest component) and its outer rim of width rim_px (scalp/skull)."""
    m = ndimage.gaussian_filter(img.astype(float), 1.5) > 12
    lab, n = ndimage.label(m)
    if n == 0:
        return m, m
    m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    m = ndimage.binary_fill_holes(m)
    inner = ndimage.binary_erosion(m, iterations=rim_px)
    return m, m & ~inner


def integrated_gradients(model: torch.nn.Module, x_u8: torch.Tensor, target: int, steps: int) -> np.ndarray:
    """IG with an all-black baseline; returns |IG| per pixel, shape (B, H, W)."""
    x = x_u8.float().div(255.0).unsqueeze(1)
    total = torch.zeros_like(x)
    for a in torch.linspace(1.0 / steps, 1.0, steps, device=x.device):
        xi = (a * x).requires_grad_(True)
        out = model((xi - 0.449) / 0.226)[:, target].sum()
        (g,) = torch.autograd.grad(out, xi)
        total += g
    ig = (x * total / steps).abs()
    return ig[:, 0].detach().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--step", type=int, default=3, help="use every k-th slice")
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--rim-px", type=int, default=6, help="rim width in px at 128 px (about 1 cm)")
    ap.add_argument("--out", type=Path, default=Path("results/attribution"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    X = np.load(Path(cfg["cache_dir"]) / f"images_{cfg['image_size']}.npy", mmap_mode="r")
    meta = pd.read_csv(Path(cfg["cache_dir"]) / "meta.csv")
    folds = pd.read_csv(args.run / "folds.csv").merge(meta[["image_id", "scan", "session", "slice_index"]], on="image_id")
    sel = folds[(folds["scan"] == 1) & (folds["session"] == "MR1") & ((folds["slice_index"] - 100) % args.step == 0)].copy()
    sel["bin"] = bin_slices(sel["slice_index"], 10)
    n_cls = 2
    recs, maps = [], {}
    for f in sorted(sel["fold"].unique()):
        ck = args.run / "checkpoints" / f"fold{f}.pt"
        model = build_model(cfg["arch"], n_cls, pretrained=False).cuda().eval()
        model.load_state_dict(torch.load(ck, map_location="cuda"))
        cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
        d = sel[sel["fold"] == f]
        for i in range(0, len(d), 64):
            b = d.iloc[i:i + 64]
            xu8 = torch.from_numpy(np.array(X[b["image_id"].to_numpy()])).cuda()
            with torch.no_grad():
                prob = torch.softmax(model(to_input(xu8, False)), 1)[:, 1].cpu().numpy()
            gc = cam(input_tensor=to_input(xu8, False), targets=[ClassifierOutputTarget(1)] * len(b))
            ig = integrated_gradients(model, xu8, 1, args.ig_steps)
            for j, (_, r) in enumerate(b.iterrows()):
                img = np.asarray(X[r["image_id"]])
                head, rim = head_regions(img, args.rim_px)
                rec = {"fold": f, "subject_id": r["subject_id"], "label": r["label"], "slice_index": r["slice_index"],
                       "bin": r["bin"], "prob_1": prob[j]}
                for name, a in (("gradcam", gc[j]), ("ig", ig[j])):
                    tot = a.sum()
                    if tot <= 0:  # Grad-CAM is all zero when no positive evidence: leave shares undefined
                        rec[f"{name}_background"] = rec[f"{name}_rim"] = rec[f"{name}_inner"] = np.nan
                        continue
                    rec[f"{name}_background"] = a[~head].sum() / tot
                    rec[f"{name}_rim"] = a[rim].sum() / tot
                    rec[f"{name}_inner"] = a[head & ~rim].sum() / tot
                    key = (name, r["bin"], int(r["label"]))
                    s, c = maps.get(key, (0.0, 0))
                    maps[key] = (s + a / tot, c + 1)
                key = ("image", r["bin"], int(r["label"]))
                s, c = maps.get(key, (0.0, 0))
                maps[key] = (s + img / 255.0, c + 1)
                recs.append(rec)
        print(f"fold {f}: {len(d)} slices")
        del model, cam
        torch.cuda.empty_cache()
    reg = pd.DataFrame(recs)
    reg.to_csv(args.out / f"{args.tag}_regions.csv", index=False)
    # area shares of the regions, the "no preference" reference for the attribution shares
    area = []
    for iid in sel["image_id"].to_numpy()[:: max(1, len(sel) // 300)]:
        img = np.asarray(X[iid])
        head, rim = head_regions(img, args.rim_px)
        area.append(((~head).mean(), rim.mean(), (head & ~rim).mean()))
    area = np.array(area).mean(0)
    for name in ("gradcam", "ig"):
        print(f"{name}: {int(reg[f'{name}_inner'].isna().sum())} of {len(reg)} slices with an all-zero map (excluded)")
    tab = reg.groupby("bin")[[c for c in reg.columns if c.startswith(("gradcam_", "ig_"))]].mean()
    lines = [f"# Attribution vs slice position ({args.tag})\n",
             f"Held-out subjects only, mpr-1 of MR1, every {args.step}th slice: {len(reg)} slices, "
             f"{reg['subject_id'].nunique()} subjects. Shares of total |attribution| (target: CDR >= 0.5).",
             f"Area shares (reference if attribution were uniform): background {area[0]:.2f}, rim {area[1]:.2f}, "
             f"inner head {area[2]:.2f}.\n",
             "| bin | Grad-CAM background | Grad-CAM rim | Grad-CAM inner | IG background | IG rim | IG inner |",
             "|---|---|---|---|---|---|---|"]
    for b, r in tab.iterrows():
        lines.append(f"| {b} | {r['gradcam_background']:.2f} | {r['gradcam_rim']:.2f} | {r['gradcam_inner']:.2f} | "
                     f"{r['ig_background']:.2f} | {r['ig_rim']:.2f} | {r['ig_inner']:.2f} |")
    (args.out / f"{args.tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    # mean maps per bin: rows = mean image, Grad-CAM (CDR>=0.5), IG (CDR>=0.5), IG (CDR 0)
    bins = sorted({k[1] for k in maps}, key=lambda s: int(s.split("-")[0]))
    rows = [("image", 1, "mean image, CDR>=0.5"), ("gradcam", 1, "Grad-CAM, CDR>=0.5"),
            ("ig", 1, "|IG|, CDR>=0.5"), ("ig", 0, "|IG|, CDR 0")]
    fig, ax = plt.subplots(len(rows), len(bins), figsize=(2.2 * len(bins), 1.4 * len(rows) + 0.5))
    for i, (name, lab, title) in enumerate(rows):
        for j, b in enumerate(bins):
            s, c = maps.get((name, b, lab), (np.zeros((128, 128)), 1))
            m = (s / c)[32:96]  # the head occupies the central half rows after square padding
            a = ax[i, j]
            if name == "image":
                a.imshow(m, cmap="gray")
            else:
                a.imshow(maps[("image", b, lab)][0][32:96] / maps[("image", b, lab)][1], cmap="gray")
                a.imshow(m, cmap="inferno", alpha=0.6, vmax=np.percentile(m, 99.5))
            a.set_xticks([])
            a.set_yticks([])
            if i == 0:
                a.set_title(f"slices {b}", fontsize=8)
            if j == 0:
                a.set_ylabel(title, fontsize=7)
    fig.suptitle(f"Mean attribution on held-out subjects ({args.tag})", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out / f"{args.tag}_maps.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
