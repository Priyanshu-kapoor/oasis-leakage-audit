"""Cross-validated CNN training on cached slices.

Usage:
    python -m src.train configs/resnet18_subject_binary.yaml

For every outer fold of the chosen split: train on the other folds (an inner validation set with the same
grouping picks the epoch), predict the held-out fold. All out-of-fold predictions go to one
results/<run_name>/predictions.csv; metrics.json holds slice- and subject-level metrics with
subject-bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torchvision import models

from src.evaluate import evaluate_predictions, summary_table
from src.splits import inner_val_split, make_folds

IMAGENET_GRAY_MEAN, IMAGENET_GRAY_STD = 0.449, 0.226  # mean of the ImageNet RGB means / stds


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (cuDNN autotuning stays on for speed; runs are near- not bit-exact)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    """Read a YAML config, filling defaults."""
    cfg = {
        "split": "subject_level", "task": "binary", "image_size": 128, "n_folds": 5, "seed": 0,
        "folds_to_run": None, "epochs": 10, "batch_size": 128, "lr": 3e-4, "weight_decay": 1e-4,
        "arch": "resnet18", "pretrained": True, "class_weight": "balanced", "augment": True,
        "select_epoch": True, "n_boot": 1000, "cache_dir": "data/cache", "results_dir": "results",
        "subset_subjects": None, "subset_slices_per_subject": None, "amp": True, "save_checkpoints": False, "shuffle_subject_labels": False, "leak_slices_per_test_subject": 0, "train_subject_frac": 1.0,
        "input_mask": "none",
    }
    user = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(user) - set(cfg) - {"run_name"}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg.update(user)
    cfg.setdefault("run_name", Path(path).stem)
    return cfg


def load_data(cfg: dict) -> tuple[np.ndarray, pd.DataFrame]:
    """Memory-map the uint8 image cache and read its metadata (row i of meta = image i of the array)."""
    cache = Path(cfg["cache_dir"])
    meta = pd.read_csv(cache / "meta.csv")
    X = np.load(cache / f"images_{cfg['image_size']}.npy", mmap_mode="r")
    if len(X) != len(meta):
        raise ValueError(f"cache has {len(X)} images but meta has {len(meta)} rows")
    meta["row"] = np.arange(len(meta))
    return X, meta


def apply_subset(meta: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Optional small subset (for smoke tests): n subjects (stratified by class), k evenly spaced slices each."""
    n_sub, k = cfg["subset_subjects"], cfg["subset_slices_per_subject"]
    if not n_sub:
        return meta
    rng = np.random.default_rng(cfg["seed"])
    subj = meta.groupby("subject_id")["cdr_class"].first()
    # take subjects round-robin across classes so the subset keeps every class that exists
    by_class = {c: list(rng.permutation(s.index)) for c, s in subj.groupby(subj)}
    chosen: list[str] = []
    while len(chosen) < n_sub and any(by_class.values()):
        for c in sorted(by_class):
            if by_class[c] and len(chosen) < n_sub:
                chosen.append(by_class[c].pop())
    m = meta[meta["subject_id"].isin(chosen)]
    if k:
        parts = []
        for _, d in m.groupby("subject_id"):
            d = d.sort_values(["scan_id", "slice_index"])
            idx = np.linspace(0, len(d) - 1, min(k, len(d))).round().astype(int)
            parts.append(d.iloc[np.unique(idx)])
        m = pd.concat(parts)
    return m.reset_index(drop=True)


def build_model(arch: str, n_classes: int, pretrained: bool) -> nn.Module:
    """ResNet-18 or EfficientNet-B0 with a 1-channel stem: pretrained RGB stem weights are summed over colour."""
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        c = m.features[0][0]
        w = c.weight.data.sum(1, keepdim=True)
        m.features[0][0] = nn.Conv2d(1, c.out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        m.features[0][0].weight.data.copy_(w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        return m
    if arch != "resnet18":
        raise ValueError(f"unsupported arch {arch}")
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    w = m.conv1.weight.data.sum(1, keepdim=True)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    m.conv1.weight.data.copy_(w)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def to_input(xb: torch.Tensor, augment: bool) -> torch.Tensor:
    """uint8 (B,H,W) on GPU -> normalised float (B,1,H,W); optional flip + small shift augmentation."""
    x = xb.float().div_(255.0).unsqueeze(1)
    if augment:
        # Left-right mirror. In these slices anterior-posterior runs along the image width and the
        # left-right axis along the height (checked by viewing images), so the anatomical mirror is a
        # flip of the HEIGHT axis (-2). Flipping the width would swap front and back of the head.
        flip = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-2), x)
        # random translation up to 6% of the side via affine grid (no rotation, no intensity change)
        t = (torch.rand(x.shape[0], 2, device=x.device) - 0.5) * 0.12
        theta = torch.zeros(x.shape[0], 2, 3, device=x.device)
        theta[:, 0, 0] = 1
        theta[:, 1, 1] = 1
        theta[:, :, 2] = t
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
    return (x - IMAGENET_GRAY_MEAN) / IMAGENET_GRAY_STD


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, bs: int, amp: bool) -> np.ndarray:
    """Softmax probabilities for a uint8 image tensor."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(torch.softmax(model(to_input(xb, False)).float(), 1).cpu())
    return torch.cat(out).numpy()


def train_fold(Xtr: torch.Tensor, ytr: np.ndarray, Xva: torch.Tensor, yva: np.ndarray, n_classes: int,
               cfg: dict, seed: int) -> tuple[nn.Module, list[dict]]:
    """Train one model; keep the weights of the epoch with the best inner-validation balanced accuracy."""
    from sklearn.metrics import balanced_accuracy_score
    set_seed(seed)
    model = build_model(cfg["arch"], n_classes, cfg["pretrained"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * int(np.ceil(len(ytr) / cfg["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=max(steps, 1), pct_start=0.1)
    counts = np.bincount(ytr, minlength=n_classes).astype(float)
    if cfg["class_weight"] == "balanced":
        w = counts.sum() / (n_classes * np.maximum(counts, 1))
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32).cuda())
    else:
        loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    ytr_t = torch.from_numpy(np.array(ytr, copy=True)).long()  # pandas 3 returns read-only arrays
    gen = torch.Generator().manual_seed(seed)
    history, best, best_state = [], -1.0, None
    for ep in range(cfg["epochs"]):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(ytr), generator=gen)
        total, n = 0.0, 0
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            xb = Xtr[idx].cuda(non_blocking=True)
            yb = ytr_t[idx].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
                loss = loss_fn(model(to_input(xb, cfg["augment"])), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:  # AMP skips the optimizer step on overflow; don't advance the LR then
                sched.step()
            total += loss.item() * len(idx)
            n += len(idx)
        rec = {"epoch": ep + 1, "train_loss": total / max(n, 1), "seconds": time.time() - t0}
        if len(yva):
            pva = predict(model, Xva, 512, cfg["amp"])
            rec["val_bacc"] = float(balanced_accuracy_score(yva, pva.argmax(1)))
            if cfg["select_epoch"] and rec["val_bacc"] > best:
                best = rec["val_bacc"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append(rec)
        print(f"    epoch {rec['epoch']}: loss {rec['train_loss']:.4f}  val bacc {rec.get('val_bacc', float('nan')):.3f}"
              f"  ({rec['seconds']:.1f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def plot_run(out: Path, histories: dict[int, list[dict]], res: dict, class_names: list[str]) -> None:
    """Training curves per fold and the subject-level (mean prob) confusion matrix."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for f, h in histories.items():
        ax[0].plot([r["epoch"] for r in h], [r["train_loss"] for r in h], label=f"fold {f}")
        if "val_bacc" in h[0]:
            ax[1].plot([r["epoch"] for r in h], [r["val_bacc"] for r in h], label=f"fold {f}")
    ax[0].set(xlabel="epoch", ylabel="train loss")
    ax[1].set(xlabel="epoch", ylabel="inner-val balanced acc")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    plt.close(fig)
    for level in ("slice", "subject_mean_prob"):
        cm = np.array(res[level]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)), xlabel="predicted", ylabel="true",
               title=level)
        ax.set_xticklabels(class_names, rotation=30, fontsize=7)
        ax.set_yticklabels(class_names, fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{level}.png", dpi=120)
        plt.close(fig)


def run(cfg: dict) -> dict:
    """Run the full cross-validation described by cfg and write the run folder."""
    from src.data.parse import task_class_names
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    out = Path(cfg["results_dir"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    set_seed(cfg["seed"])
    X, meta = load_data(cfg)
    meta = apply_subset(meta, cfg)
    folds = make_folds(meta, cfg["split"], cfg["task"], cfg["n_folds"], cfg["seed"])
    folds = folds.merge(meta, on=["image_id", "subject_id"], how="left", validate="one_to_one")
    folds = folds.drop(columns=[c for c in folds.columns if c.endswith("_y")])
    if cfg["shuffle_subject_labels"]:
        # Memorisation control: each subject gets the label of another subject (a permutation over subjects, so class
        # counts are kept and all images of a subject share one, now meaningless, label). Folds stay as built.
        subj = folds.groupby("subject_id")["label"].first()
        perm = np.random.default_rng(cfg["seed"] + 999).permutation(subj.to_numpy())
        folds["label"] = folds["subject_id"].map(dict(zip(subj.index, perm)))
        print(f"  shuffle_subject_labels: {int((perm != subj.to_numpy()).sum())} of {len(subj)} subjects changed label")
    folds[["image_id", "subject_id", "group", "label", "fold"]].to_csv(out / "folds.csv", index=False)
    class_names = task_class_names(cfg["task"])
    n_classes = len(class_names)
    print(f"[{cfg['run_name']}] {len(folds)} images, {folds['subject_id'].nunique()} subjects, split={cfg['split']}, "
          f"task={cfg['task']}, classes={class_names}")
    t_load = time.time()
    rows = np.sort(folds["row"].to_numpy())
    X_all = torch.from_numpy(np.array(X[rows], copy=True))  # load only the rows we need
    if cfg["input_mask"] != "none":
        # Task 3 masking: keep only one region (labels from scripts/masks.py: 0 background, 1 rim, 2 inner head)
        keep = {"inner": 2, "rim": 1}[cfg["input_mask"]]
        R = np.load(Path(cfg["cache_dir"]) / f"regions_{cfg['image_size']}.npy", mmap_mode="r")
        X_all = X_all * torch.from_numpy(np.array(R[rows]) == keep)
        print(f"  input_mask={cfg['input_mask']}: kept region {keep}, mean kept fraction "
              f"{float((X_all > 0).float().mean()):.3f}")
    pos = {r: i for i, r in enumerate(rows)}
    folds["pos"] = folds["row"].map(pos)
    print(f"  loaded {tuple(X_all.shape)} uint8 in {time.time() - t_load:.1f}s")
    preds, histories, fold_secs = [], {}, {}
    run_folds = cfg["folds_to_run"] if cfg["folds_to_run"] is not None else list(range(cfg["n_folds"]))
    for f in run_folds:
        t0 = time.time()
        tr = folds[folds["fold"] != f].reset_index(drop=True)
        te = folds[folds["fold"] == f].reset_index(drop=True)
        if cfg["leak_slices_per_test_subject"] > 0:
            # Leakage dose-response: move k random images of every test subject into training; score the rest.
            k = cfg["leak_slices_per_test_subject"]
            leak = te.groupby("subject_id", group_keys=False).sample(n=k, random_state=cfg["seed"] * 100 + f)
            tr = pd.concat([tr, leak], ignore_index=True)
            te = te.drop(leak.index).reset_index(drop=True)
            print(f"  leak: {len(leak)} images of {leak['subject_id'].nunique()} test subjects moved to training")
        if cfg["train_subject_frac"] < 1.0:
            # Learning curve: keep a class-stratified random fraction of the TRAINING subjects; the test fold is untouched.
            ts = tr.groupby("subject_id")["label"].first()
            keep = ts.groupby(ts, group_keys=False).sample(frac=cfg["train_subject_frac"],
                                                           random_state=cfg["seed"] * 100 + f).index
            tr = tr[tr["subject_id"].isin(keep)].reset_index(drop=True)
            print(f"  train_subject_frac={cfg['train_subject_frac']}: {len(keep)} training subjects kept")
        va_mask = inner_val_split(tr, cfg["split"], cfg["seed"] + f) if cfg["select_epoch"] else np.zeros(len(tr), bool)
        fit, va = tr[~va_mask], tr[va_mask]
        print(f"  fold {f}: train {len(fit)} / inner-val {len(va)} / test {len(te)} images "
              f"({te['subject_id'].nunique()} test subjects)")
        model, hist = train_fold(X_all[fit["pos"].to_numpy().copy()].pin_memory(), fit["label"].to_numpy(),
                                 X_all[va["pos"].to_numpy().copy()], va["label"].to_numpy(), n_classes, cfg,
                                 cfg["seed"] * 100 + f)
        histories[f] = hist
        p = predict(model, X_all[te["pos"].to_numpy().copy()], 512, cfg["amp"])
        d = te[["image_id", "subject_id", "session", "scan_id", "slice_index", "label", "fold"]].copy()
        for k in range(n_classes):
            d[f"prob_{k}"] = p[:, k]
        d["pred"] = p.argmax(1)
        preds.append(d)
        fold_secs[f] = time.time() - t0
        if cfg["save_checkpoints"]:  # weights of the selected epoch, for attribution maps (git-ignored)
            (out / "checkpoints").mkdir(exist_ok=True)
            torch.save(model.state_dict(), out / "checkpoints" / f"fold{f}.pt")
        del model
        torch.cuda.empty_cache()
    pred_df = pd.concat(preds, ignore_index=True)
    pred_df.to_csv(out / "predictions.csv", index=False)
    res = evaluate_predictions(pred_df, n_classes, n_boot=cfg["n_boot"], seed=cfg["seed"])
    res["config"] = cfg
    res["class_names"] = class_names
    res["history"] = {str(k): v for k, v in histories.items()}
    res["seconds_per_fold"] = {str(k): v for k, v in fold_secs.items()}
    res["mean_seconds_per_epoch"] = float(np.mean([r["seconds"] for h in histories.values() for r in h]))
    res["n_train_images_fold0"] = int((folds["fold"] != run_folds[0]).sum())
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    plot_run(out, histories, res, class_names)
    print(summary_table(res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
