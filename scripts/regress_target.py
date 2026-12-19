"""Can a CNN read global atrophy (nWBV) off the 2D slices? ResNet-18 regression of nWBV, subject-level folds.

Target: the subject's nWBV (OASIS table, from the 3D scan), standardised on the training fold. Every slice of a subject
gets the subject's value; the subject prediction is the mean over its slices. Same architecture, 1-channel stem,
augmentation and AMP as src/train.py; MSE loss; fixed epochs (no epoch selection, so no validation set is needed and
the test fold is never used for any choice). Reported: Pearson r and MAE between predicted and true nWBV per subject,
and the AUROC of the predicted nWBV for CDR >= 0.5 (all subjects and age >= 60), to compare with the classifier.

With --target age --healthy-only it is a "brain age" model: trained on the CDR 0 subjects of the training folds only,
then applied to every test subject; brain-age gap = predicted - true age (Cole & Franke, 2017, Trends in Neurosciences).

Usage:
    python scripts/regress_target.py --split subject_level --seed 0 --epochs 6
    python scripts/regress_target.py --target age --healthy-only --seed 0
Writes results/regress_nwbv_<split>_s<seed>/ (predictions.csv, metrics.json).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.splits import make_folds  # noqa: E402
from src.train import build_model, set_seed, to_input  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="subject_level")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--target", choices=["nwbv", "age"], default="nwbv")
    ap.add_argument("--healthy-only", action="store_true", help="train on CDR 0 subjects only")
    args = ap.parse_args()
    tag = "brainage" if args.target == "age" else "regress_nwbv"
    out = Path("results") / f"{tag}{'_healthy' if args.healthy_only and args.target != 'age' else ''}_{args.split}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    meta = pd.read_csv(args.cache / "meta.csv")
    meta["row"] = np.arange(len(meta))
    folds = make_folds(meta, args.split, "binary", 5, args.seed).merge(
        meta[["image_id", "row", "nwbv", "age", "slice_index"]], on="image_id")
    X = torch.from_numpy(np.load(args.cache / "images_128.npy", mmap_mode="r")[np.sort(folds["row"].to_numpy())].copy())
    pos = {r: i for i, r in enumerate(np.sort(folds["row"].to_numpy()))}
    folds["pos"] = folds["row"].map(pos)
    parts = []
    t0 = time.time()
    for f in range(5):
        tr, te = folds[folds["fold"] != f], folds[folds["fold"] == f]
        if args.healthy_only:
            tr = tr[tr["label"] == 0]
        mu, sd = tr[args.target].mean(), tr[args.target].std()
        ytr = torch.tensor(((tr[args.target] - mu) / sd).to_numpy(), dtype=torch.float32)
        Xtr = X[tr["pos"].to_numpy()]
        set_seed(args.seed * 100 + f)
        model = build_model("resnet18", 1, True).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        steps = args.epochs * int(np.ceil(len(tr) / args.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
        scaler = torch.amp.GradScaler("cuda")
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(len(tr))
            tot = 0.0
            for i in range(0, len(perm), args.batch):
                idx = perm[i:i + args.batch]
                xb, yb = Xtr[idx].cuda(non_blocking=True), ytr[idx].cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = nn.functional.mse_loss(model(to_input(xb, True)).float().squeeze(1), yb)
                opt.zero_grad(set_to_none=True)
                scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale:
                    sched.step()
                tot += loss.item() * len(idx)
            print(f"  fold {f} epoch {ep + 1}: train MSE {tot / len(tr):.3f} ({time.time() - t0:.0f}s)")
        model.eval()
        Xte = X[te["pos"].to_numpy()]
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xte), 512):
                with torch.autocast("cuda", dtype=torch.float16):
                    preds.append(model(to_input(Xte[i:i + 512].cuda(), False)).float().squeeze(1).cpu().numpy())
        d = te[["image_id", "subject_id", "slice_index", "label", "fold", "nwbv", "age"]].copy()
        d["pred"] = np.concatenate(preds) * sd + mu
        parts.append(d)
        del model
        torch.cuda.empty_cache()
    pred = pd.concat(parts, ignore_index=True)
    pred.to_csv(out / "predictions.csv", index=False)
    s = pred.groupby("subject_id").agg(label=("label", "first"), nwbv=("nwbv", "first"), age=("age", "first"),
                                       pred=("pred", "mean"))
    old = s[s["age"] >= 60]
    if args.target == "nwbv":
        res = {"n_subjects": len(s), "pearson_r_subject": float(np.corrcoef(s["pred"], s["nwbv"])[0, 1]),
               "mae_subject": float((s["pred"] - s["nwbv"]).abs().mean()),
               "pearson_r_age60": float(np.corrcoef(old["pred"], old["nwbv"])[0, 1]),
               "auroc_pred_nwbv_vs_label": float(roc_auc_score(s["label"], -s["pred"])),
               "auroc_true_nwbv_vs_label": float(roc_auc_score(s["label"], -s["nwbv"])),
               "auroc_pred_nwbv_vs_label_age60": float(roc_auc_score(old["label"], -old["pred"])),
               "auroc_true_nwbv_vs_label_age60": float(roc_auc_score(old["label"], -old["nwbv"]))}
    else:
        s["gap"] = s["pred"] - s["age"]
        old = s[s["age"] >= 60]
        h = s[s["label"] == 0]
        res = {"n_subjects": len(s), "mae_healthy": float(h["gap"].abs().mean()),
               "pearson_r_healthy": float(np.corrcoef(h["pred"], h["age"])[0, 1]),
               "mean_gap_cdr0": float(s.loc[s.label == 0, "gap"].mean()),
               "mean_gap_cdr05plus": float(s.loc[s.label == 1, "gap"].mean()),
               "mean_gap_cdr0_age60": float(old.loc[old.label == 0, "gap"].mean()),
               "mean_gap_cdr05plus_age60": float(old.loc[old.label == 1, "gap"].mean()),
               "auroc_gap_vs_label": float(roc_auc_score(s["label"], s["gap"])),
               "auroc_gap_vs_label_age60": float(roc_auc_score(old["label"], old["gap"]))}
        s.to_csv(out / "subjects.csv")
    res["args"] = {k: str(v) for k, v in vars(args).items()}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
