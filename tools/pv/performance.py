"""Export a served Round 3 model's test performance for the website (F10).

Writes ``performance.json``: **aggregate statistics only** (AUROC and AUPRC
with 95% bootstrap CIs, ROC and PR curves with pointwise bootstrap bands, a
10-bin reliability diagram), never a per-stay label or score. Run it on the
credentialed machine that holds the data, then copy the file next to the
checkpoints on the server (``checkpoints/performance/performance.json``)::

    python -m tools.pv.performance --runs \\
        mortality=RUN_DIR_OF_r3-fusion-001 \\
        pneumonia=RUN_DIR_OF_pneumonia-48h_r3-fusion-001 \\
        --out checkpoints/performance/performance.json

Scoring is Round 3's own: the best checkpoint, the head chosen on validation,
the task's target class (mortality 0, pneumonia phenotype 21), on the test
split. The head outputs are logits; the reliability diagram uses their
sigmoid, the uncalibrated probability the site shows.

The statistics are pure numpy (``summarize``) so they are unit-tested on
synthetic scores without data or torch.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

#: Fixed grids the curves are reported on, so bootstrap bands line up.
FPR_GRID = np.linspace(0.0, 1.0, 51)
RECALL_GRID = np.linspace(0.0, 1.0, 51)
RELIABILITY_BINS = 10


# ── Statistics (pure numpy) ──────────────────────────────────────────────────


def roc_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(fpr, tpr) at every distinct threshold, from (0, 0) to (1, 1). Ties grouped."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    pos, neg = tps[-1], fps[-1]
    tpr = np.r_[0.0, tps / pos]
    fpr = np.r_[0.0, fps / neg]
    return fpr, tpr


def pr_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(recall, precision) at every distinct threshold, recall ascending."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[distinct]
    predicted = distinct + 1
    recall = tps / tps[-1]
    precision = tps / predicted
    return np.r_[0.0, recall], np.r_[precision[0], precision]


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr = roc_curve(labels, scores)
    # Trapezoid rule by hand: np.trapezoid is numpy>=2 only, np.trapz is gone there.
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def auprc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (step-wise), as sklearn.metrics.average_precision_score."""
    recall, precision = pr_curve(labels, scores)
    return float(np.sum(np.diff(recall) * precision[1:]))


def _tpr_at(labels, scores, grid):
    fpr, tpr = roc_curve(labels, scores)
    # Highest TPR reached at or below each FPR (the ROC is a step function).
    return np.array([tpr[fpr <= g].max() for g in grid])


def _precision_at(labels, scores, grid):
    recall, precision = pr_curve(labels, scores)
    # Interpolated precision: the best precision at or beyond each recall.
    return np.array([precision[recall >= g].max() if np.any(recall >= g) else 0.0 for g in grid])


def _ci(values: np.ndarray) -> list[float]:
    lo, hi = np.nanpercentile(values, [2.5, 97.5], axis=0)
    return [float(lo), float(hi)]


def reliability(labels: np.ndarray, probs: np.ndarray, bins: int = RELIABILITY_BINS) -> dict:
    """Equal-width bins of predicted probability: mean prediction vs observed rate."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(probs, edges[1:-1]), 0, bins - 1)
    out, ece = [], 0.0
    for b in range(bins):
        mask = which == b
        n = int(mask.sum())
        if n == 0:
            out.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": 0,
                        "meanPredicted": None, "observed": None})  # fmt: skip
            continue
        mean_p, observed = float(probs[mask].mean()), float(labels[mask].mean())
        ece += n / len(probs) * abs(mean_p - observed)
        out.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": n,
                    "meanPredicted": mean_p, "observed": observed})  # fmt: skip
    return {"bins": out, "ece": float(ece)}


def summarize(labels, logits, *, iters: int = 1000, seed: int = 0) -> dict:
    """Every number the performance page shows, from test labels and head logits."""
    y = np.asarray(labels, dtype=float).ravel()
    z = np.asarray(logits, dtype=float).ravel()
    if y.shape != z.shape or y.size == 0:
        raise ValueError("labels and scores must be the same non-empty length")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("labels must be 0 or 1")
    if y.sum() in (0, y.size):
        raise ValueError("both classes must be present")
    probs = 1.0 / (1.0 + np.exp(-z))

    rng = np.random.default_rng(seed)
    boot_roc, boot_prc, boot_tpr, boot_prec = [], [], [], []
    for _ in range(iters):
        idx = rng.integers(0, y.size, y.size)
        yb, zb = y[idx], z[idx]
        if yb.sum() in (0, yb.size):
            continue  # a resample with one class has no curve
        boot_roc.append(auroc(yb, zb))
        boot_prc.append(auprc(yb, zb))
        boot_tpr.append(_tpr_at(yb, zb, FPR_GRID))
        boot_prec.append(_precision_at(yb, zb, RECALL_GRID))

    def band(rows: list[np.ndarray]):
        if not rows:
            return None, None
        lo, hi = np.percentile(np.vstack(rows), [2.5, 97.5], axis=0)
        return lo, hi

    tpr_lo, tpr_hi = band(boot_tpr)
    prec_lo, prec_hi = band(boot_prec)
    tpr = _tpr_at(y, z, FPR_GRID)
    prec = _precision_at(y, z, RECALL_GRID)

    def points(xs, ys, lo, hi, xk, yk):
        return [
            {xk: float(x), yk: float(v),
             "lo": None if lo is None else float(lo[i]),
             "hi": None if hi is None else float(hi[i])}  # fmt: skip
            for i, (x, v) in enumerate(zip(xs, ys, strict=True))
        ]

    return {
        "n": int(y.size),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "auroc": auroc(y, z),
        "aurocCi": _ci(np.array(boot_roc)) if boot_roc else None,
        "auprc": auprc(y, z),
        "auprcCi": _ci(np.array(boot_prc)) if boot_prc else None,
        "bootstrapIters": len(boot_roc),
        "roc": points(FPR_GRID, tpr, tpr_lo, tpr_hi, "fpr", "tpr"),
        "pr": points(RECALL_GRID, prec, prec_lo, prec_hi, "recall", "precision"),
        "reliability": reliability(y, probs),
    }


# ── Scoring a served run on test (needs the data; credentialed machine only) ──


def test_scores(run_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """(labels, logits) of the target class on test, with Round 3's own scoring."""
    import torch  # noqa: PLC0415

    from . import round3  # noqa: PLC0415

    run = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    args = round3.trainer_args(run)
    best = round3._best(args)  # noqa: SLF001 - the same checkpoint score_variant uses
    if not best.is_file():
        raise SystemExit(f"[performance] no best checkpoint at {best}")
    opts = SimpleNamespace(preload=False)
    loaders = (
        round3.cache_loaders(run, args, opts.preload)
        if run.get("cached")
        else round3.live_loaders(args)
    )
    args.resume = False
    args.bootstrap_iters = 0
    trainer = round3.build_trainer(args, loaders)
    trainer.load_state(str(best))
    if getattr(trainer, "best_head", None) is None:
        trainer.best_head = trainer.choose_head_on_validation()
    trainer.model.eval()
    target = round3.TARGET[run["task"]]
    with torch.no_grad():
        test_y, test_p = round3.predict_heads(trainer, trainer.test_dl)
    info = {"runId": run.get("id") or Path(run_dir).name, "task": run["task"],
            "head": trainer.best_head, "modalities": args.modalities}  # fmt: skip
    return test_y[:, target], test_p[trainer.best_head][:, target], info


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", nargs="+", required=True, metavar="TASK=RUN_DIR",
                   help="mortality=… and/or pneumonia=…, each a Round 3 run directory")  # fmt: skip
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=1000, help="bootstrap resamples (paper: 1000)")
    args = p.parse_args(argv)

    tasks: dict[str, dict] = {}
    for spec in args.runs:
        task, _, run_dir = spec.partition("=")
        if task not in ("mortality", "pneumonia") or not run_dir:
            raise SystemExit(f"--runs expects mortality=DIR or pneumonia=DIR, got {spec!r}")
        labels, logits, info = test_scores(Path(run_dir))
        tasks[task] = {**info, "split": "test", **summarize(labels, logits, iters=args.iters)}
        t = tasks[task]
        print(f"[performance] {task}: n={t['n']} AUROC {t['auroc']:.3f} "
              f"AUPRC {t['auprc']:.3f}")  # fmt: skip

    out = {"generatedAt": datetime.now(UTC).isoformat(), "tasks": tasks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Aggregates only: assert nothing per-stay slipped in before writing.
    for t in tasks.values():
        assert not any(isinstance(v, list) and len(v) > 100 for v in t.values())
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[performance] wrote {args.out}")
    return out


if __name__ == "__main__":
    main()
