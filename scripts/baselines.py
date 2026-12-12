"""Raw-pixel memorisation probes: k-NN and logistic regression on every split type.

If a model is near-perfect on the random-image split but collapses on the subject split while using nothing but raw
pixels, the random split is rewarding near-duplicate lookup, not disease recognition.

Usage:
    python scripts/baselines.py --task binary --seeds 0 --px 64
Per split and method writes results/baselines/<method>_<split>_<task>_px<px>_seed<k>/ with predictions.csv,
metrics.json, and (k-NN) the nearest-neighbour distance of every test image to the training set and whether that
neighbour belongs to the same subject.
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
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import evaluate_predictions, summary_table  # noqa: E402
from src.splits import SPLIT_TYPES, make_folds  # noqa: E402


def features(cache: Path, px: int) -> np.ndarray:
    """Downsample the 128 px cache to px x px float32 vectors in [0, 1] (area averaging on the GPU)."""
    X = np.load(cache / "images_128.npy", mmap_mode="r")
    out = np.empty((len(X), px * px), dtype=np.float32)
    for i in range(0, len(X), 4096):
        t = torch.from_numpy(np.ascontiguousarray(X[i:i + 4096])).cuda().float().div(255).unsqueeze(1)
        out[i:i + 4096] = F.adaptive_avg_pool2d(t, px).flatten(1).cpu().numpy()
    return out


def knn(Xtr: torch.Tensor, ytr: np.ndarray, str_: np.ndarray, Xte: torch.Tensor, ste: np.ndarray, n_classes: int,
        k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Euclidean k-NN on the GPU. Returns class vote shares, 1-NN distance, 1-NN same-subject flag."""
    ytr_t = torch.from_numpy(ytr).cuda()
    probs, d1, same = [], [], []
    tr_sq = (Xtr ** 2).sum(1)
    for i in range(0, len(Xte), 1024):
        q = Xte[i:i + 1024]
        d2 = (q ** 2).sum(1, keepdim=True) + tr_sq[None] - 2 * q @ Xtr.T
        dist, idx = torch.topk(d2.clamp_min(0), k, dim=1, largest=False)
        votes = F.one_hot(ytr_t[idx], n_classes).float().mean(1)
        probs.append(votes.cpu().numpy())
        d1.append(dist[:, 0].sqrt().cpu().numpy())
        same.append(idx[:, 0].cpu().numpy())
    nn_idx = np.concatenate(same)
    return np.concatenate(probs), np.concatenate(d1), str_[nn_idx] == ste


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--task", default="binary")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--px", type=int, default=64)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--splits", nargs="+", default=list(SPLIT_TYPES))
    ap.add_argument("--methods", nargs="+", default=["knn", "logreg"])
    ap.add_argument("--subset-rows", type=Path, default=None, help="optional CSV of image_id to restrict to (smoke test)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("results/baselines"))
    args = ap.parse_args()

    from src.data.parse import task_class_names
    meta = pd.read_csv(args.cache / "meta.csv")
    if args.subset_rows:
        meta = meta[meta["image_id"].isin(pd.read_csv(args.subset_rows)["image_id"])].reset_index(drop=True)
    Xall = features(args.cache, args.px)
    n_classes = len(task_class_names(args.task))
    summary = []
    for split in args.splits:
        for seed in args.seeds:
            try:
                folds = make_folds(meta, split, args.task, args.n_folds, seed)
            except ValueError as e:
                print(f"skip {split}: {e}")
                break
            folds = folds.merge(meta[["image_id", "slice_index", "scan_id", "session"]], on="image_id")
            for method in args.methods:
                name = f"{method}_{split}_{args.task}_px{args.px}_seed{seed}"
                out = args.out / name
                if (out / "metrics.json").exists():
                    print(f"skip {name} (done)")
                    continue
                out.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                parts = []
                for f in range(args.n_folds):
                    tr, te = folds[folds["fold"] != f], folds[folds["fold"] == f]
                    Xtr, Xte = Xall[tr["image_id"].to_numpy()], Xall[te["image_id"].to_numpy()]
                    d = te[["image_id", "subject_id", "session", "scan_id", "slice_index", "label", "fold"]].copy()
                    if method == "knn":
                        p, dist, same = knn(torch.from_numpy(Xtr).cuda(), tr["label"].to_numpy(), tr["subject_id"].to_numpy(),
                                            torch.from_numpy(Xte).cuda(), te["subject_id"].to_numpy(), n_classes, args.k)
                        d["nn_dist"], d["nn_same_subject"] = dist, same
                    else:
                        sc = StandardScaler().fit(Xtr)
                        pca = PCA(n_components=min(256, len(Xtr) - 1, Xtr.shape[1]), random_state=seed).fit(sc.transform(Xtr))
                        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
                        clf.fit(pca.transform(sc.transform(Xtr)), tr["label"].to_numpy())
                        p = np.zeros((len(te), n_classes))
                        p[:, clf.classes_] = clf.predict_proba(pca.transform(sc.transform(Xte)))
                    for k in range(n_classes):
                        d[f"prob_{k}"] = p[:, k]
                    parts.append(d)
                pred = pd.concat(parts, ignore_index=True)
                pred.to_csv(out / "predictions.csv", index=False)
                res = evaluate_predictions(pred, n_classes, n_boot=args.n_boot, seed=seed)
                res.update({"method": method, "split": split, "task": args.task, "px": args.px, "seed": seed,
                            "seconds": time.time() - t0})
                if method == "knn":
                    res["nn_same_subject_rate"] = float(pred["nn_same_subject"].mean())
                    res["nn_dist_median"] = float(pred["nn_dist"].median())
                (out / "metrics.json").write_text(json.dumps(res, indent=2))
                print(f"== {name} ({time.time() - t0:.0f}s)\n{summary_table(res)}")
                summary.append({"method": method, "split": split, "seed": seed,
                                "slice_bacc": res["slice"]["balanced_accuracy"],
                                "subject_bacc": res["subject_mean_prob"]["balanced_accuracy"],
                                "nn_same_subject": res.get("nn_same_subject_rate")})
    if summary:
        s = pd.DataFrame(summary)
        s.to_csv(args.out / f"summary_{args.task}_px{args.px}.csv", index=False)
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
