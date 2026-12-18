"""Attention multiple-instance learning (MIL) over the slices of a scan: one prediction per scan, learned end to end.

Each scan is a "bag" of its 61 slices. A ResNet-18 encodes every slice to a 512-d vector; a gated attention module
(Ilse et al., 2018, "Attention-based deep multiple instance learning") gives each slice a weight that sums to 1 over the
bag; the weighted average of the slice vectors is classified. The label belongs to the subject, so the model learns
which slices matter instead of us fixing an aggregation rule, and the attention weights are a second view on Task 2.

Training: per epoch every training subject contributes one randomly chosen scan (all its sessions/repeats are
candidates), so repeats act as augmentation and no subject is over-weighted. The epoch is selected on an inner
validation split grouped by subject, as in src/train.py. Test: every scan of a held-out subject is scored; the subject
score is the mean over its scans (evaluate.py does that aggregation).

Usage:
    python -m src.mil configs/mil_subject_level_binary_s0.yaml
Writes results/<run_name>/ with predictions.csv (one row per scan), attention.csv (one row per slice), metrics.json,
curves.png.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import balanced_accuracy_score

from src.data.parse import task_class_names
from src.evaluate import evaluate_predictions, summary_table
from src.splits import inner_val_split, make_folds
from src.train import build_model, set_seed, to_input

DEFAULTS = {"split": "subject_level", "task": "binary", "image_size": 128, "n_folds": 5, "seed": 0, "epochs": 20,
            "bags_per_batch": 6, "lr": 1e-4, "weight_decay": 1e-4, "attn_dim": 128, "augment": True, "amp": True,
            "n_boot": 1000, "cache_dir": "data/cache", "results_dir": "results", "pretrained": True}


class AttentionMIL(nn.Module):
    """ResNet-18 slice encoder + gated attention pooling + linear classifier."""

    def __init__(self, n_classes: int, attn_dim: int, pretrained: bool) -> None:
        super().__init__()
        enc = build_model("resnet18", n_classes, pretrained)
        enc.fc = nn.Identity()
        self.encoder = enc
        self.att_v = nn.Linear(512, attn_dim)
        self.att_u = nn.Linear(512, attn_dim)
        self.att_w = nn.Linear(attn_dim, 1)
        self.head = nn.Linear(512, n_classes)

    def forward(self, x: torch.Tensor, bag_sizes: list[int]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """x: all slices of several bags stacked (N, 1, H, W). Returns logits (B, C) and attention per bag."""
        h = self.encoder(x)
        scores = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(1)
        logits, atts, start = [], [], 0
        for n in bag_sizes:
            a = torch.softmax(scores[start:start + n].float(), 0)
            z = (a[:, None] * h[start:start + n].float()).sum(0)
            logits.append(self.head(z))
            atts.append(a)
            start += n
        return torch.stack(logits), atts


def scan_bags(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """scan_id -> cache rows of its slices, ordered by slice index."""
    m = meta.sort_values(["scan_id", "slice_index"])
    return {s: d["row"].to_numpy() for s, d in m.groupby("scan_id")}


@torch.no_grad()
def predict_scans(model: AttentionMIL, X: np.ndarray, scans: list[str], bags: dict, amp: bool
                  ) -> tuple[np.ndarray, list[np.ndarray]]:
    """Class probabilities and attention weights for a list of scans."""
    model.eval()
    probs, atts = [], []
    for i in range(0, len(scans), 6):
        chunk = scans[i:i + 6]
        rows = [bags[s] for s in chunk]
        xb = torch.from_numpy(np.array(X[np.concatenate(rows)])).cuda()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits, a = model(to_input(xb, False), [len(r) for r in rows])
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        atts += [x.cpu().numpy() for x in a]
    return np.concatenate(probs), atts


def run(cfg: dict) -> dict:
    """Cross-validated attention-MIL; writes the run folder."""
    out = Path(cfg["results_dir"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    set_seed(cfg["seed"])
    cache = Path(cfg["cache_dir"])
    meta = pd.read_csv(cache / "meta.csv")
    meta["row"] = np.arange(len(meta))
    X = np.load(cache / f"images_{cfg['image_size']}.npy", mmap_mode="r")
    folds = make_folds(meta, cfg["split"], cfg["task"], cfg["n_folds"], cfg["seed"])
    meta = meta.merge(folds[["image_id", "label", "fold", "group"]], on="image_id")
    X = np.array(X[np.sort(meta["row"].to_numpy())]) if len(meta) < len(X) else np.array(X)
    meta["row"] = np.searchsorted(np.sort(meta["row"].to_numpy()), meta["row"].to_numpy())
    bags = scan_bags(meta)
    subj = meta.groupby("subject_id").agg(label=("label", "first"), fold=("fold", "first"), group=("group", "first"))
    scans_of = meta.groupby("subject_id")["scan_id"].unique().to_dict()
    n_classes = len(task_class_names(cfg["task"]))
    print(f"[{cfg['run_name']}] {len(subj)} subjects, {len(bags)} scans, split={cfg['split']}")
    rows, att_rows, hist = [], [], {}
    for f in range(cfg["n_folds"]):
        tr_s = subj[subj["fold"] != f].reset_index()
        te_s = subj[subj["fold"] == f].reset_index()
        va_mask = inner_val_split(tr_s.rename(columns={"subject_id": "subject_id"}), cfg["split"], cfg["seed"] + f)
        fit_s, va_s = tr_s[~va_mask], tr_s[va_mask]
        set_seed(cfg["seed"] * 100 + f)
        rng = np.random.default_rng(cfg["seed"] * 100 + f)
        model = AttentionMIL(n_classes, cfg["attn_dim"], cfg["pretrained"]).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        steps = cfg["epochs"] * int(np.ceil(len(fit_s) / cfg["bags_per_batch"]))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.1)
        counts = np.bincount(fit_s["label"], minlength=n_classes).astype(float)
        w = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32).cuda()
        loss_fn = nn.CrossEntropyLoss(weight=w)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
        va_scans = [s for sid in va_s["subject_id"] for s in scans_of[sid]]
        va_lab = va_s.set_index("subject_id")["label"]
        best, best_state, h = -1.0, None, []
        for ep in range(cfg["epochs"]):
            t0 = time.time()
            model.train()
            order = rng.permutation(len(fit_s))
            tot = 0.0
            for i in range(0, len(order), cfg["bags_per_batch"]):
                sel = fit_s.iloc[order[i:i + cfg["bags_per_batch"]]]
                chosen = [rng.choice(scans_of[s]) for s in sel["subject_id"]]
                rws = [bags[s] for s in chosen]
                xb = torch.from_numpy(np.array(X[np.concatenate(rws)])).cuda()
                yb = torch.tensor(sel["label"].to_numpy()).long().cuda()
                with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
                    logits, _ = model(to_input(xb, cfg["augment"]), [len(r) for r in rws])
                    loss = loss_fn(logits.float(), yb)
                opt.zero_grad(set_to_none=True)
                scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale:
                    sched.step()
                tot += loss.item() * len(sel)
            pv, _ = predict_scans(model, X, va_scans, bags, cfg["amp"])
            pv_s = pd.Series(pv[:, 1], index=[s.rsplit("_MR", 1)[0] for s in va_scans]).groupby(level=0).mean()
            vb = balanced_accuracy_score(va_lab.loc[pv_s.index], (pv_s > 0.5).astype(int))
            h.append({"epoch": ep + 1, "train_loss": tot / len(fit_s), "val_bacc": float(vb), "seconds": time.time() - t0})
            if vb > best:
                best, best_state = vb, {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  fold {f} epoch {ep + 1}: loss {h[-1]['train_loss']:.4f} val bacc {vb:.3f} ({h[-1]['seconds']:.1f}s)")
        hist[f] = h
        model.load_state_dict(best_state)
        te_scans = [s for sid in te_s["subject_id"] for s in scans_of[sid]]
        p, atts = predict_scans(model, X, te_scans, bags, cfg["amp"])
        lab = subj["label"]
        for s, pr, a in zip(te_scans, p, atts):
            sid = s.rsplit("_MR", 1)[0]
            r = {"subject_id": sid, "scan_id": s, "label": int(lab[sid]), "fold": f, "slice_index": -1}
            for k in range(n_classes):
                r[f"prob_{k}"] = float(pr[k])
            rows.append(r)
            sl = meta.set_index("row").loc[bags[s], "slice_index"].to_numpy()
            att_rows += [{"subject_id": sid, "scan_id": s, "label": int(lab[sid]), "slice_index": int(x), "attention": float(v)}
                         for x, v in zip(sl, a)]
        del model
        torch.cuda.empty_cache()
    pred = pd.DataFrame(rows)
    pred.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(att_rows).to_csv(out / "attention.csv", index=False)
    res = evaluate_predictions(pred, n_classes, n_boot=cfg["n_boot"], seed=cfg["seed"])
    res["config"] = cfg
    res["history"] = {str(k): v for k, v in hist.items()}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for f, h in hist.items():
        ax[0].plot([r["train_loss"] for r in h], label=f"fold {f}")
        ax[1].plot([r["val_bacc"] for r in h], label=f"fold {f}")
    ax[0].set(xlabel="epoch", ylabel="train loss")
    ax[1].set(xlabel="epoch", ylabel="inner-val subject bal. acc")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    plt.close(fig)
    print(summary_table(res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    user = yaml.safe_load(args.config.read_text()) or {}
    unknown = set(user) - set(DEFAULTS) - {"run_name"}
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}")
    cfg.update(user)
    cfg.setdefault("run_name", args.config.stem)
    if (Path(cfg["results_dir"]) / cfg["run_name"] / "metrics.json").exists():
        print(f"skip {cfg['run_name']} (metrics.json exists)")
        return
    run(cfg)


if __name__ == "__main__":
    main()
