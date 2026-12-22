"""tools.pv.performance on SYNTHETIC scores: no data, no torch."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tools.pv import performance as perf


def synthetic(n: int = 600, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(float)
    logits = rng.normal(0, 1, n) + 1.6 * y - 1.4  # separable-ish, ~20% positive
    return y, logits


def test_matches_sklearn_when_available():
    sk = pytest.importorskip("sklearn.metrics")
    y, z = synthetic()
    assert perf.auroc(y, z) == pytest.approx(sk.roc_auc_score(y, z), abs=1e-9)
    assert perf.auprc(y, z) == pytest.approx(sk.average_precision_score(y, z), abs=1e-9)


def test_perfect_and_inverted_rankers():
    y = np.array([0, 0, 1, 1], dtype=float)
    assert perf.auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert perf.auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert perf.auprc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)


def test_summary_shape_and_cis_bracket_the_estimate():
    y, z = synthetic()
    s = perf.summarize(y, z, iters=200, seed=3)
    assert s["n"] == 600 and s["positives"] == int(y.sum())
    lo, hi = s["aurocCi"]
    assert lo <= s["auroc"] <= hi
    lo, hi = s["auprcCi"]
    assert lo <= s["auprc"] <= hi
    assert len(s["roc"]) == len(perf.FPR_GRID) and len(s["pr"]) == len(perf.RECALL_GRID)
    assert s["roc"][0]["fpr"] == 0.0 and s["roc"][-1]["tpr"] == pytest.approx(1.0)
    tprs = [p["tpr"] for p in s["roc"]]
    assert tprs == sorted(tprs)  # ROC never goes down
    for p in s["roc"]:
        assert p["lo"] <= p["tpr"] + 1e-9 or p["lo"] <= p["hi"]
    bins = s["reliability"]["bins"]
    assert len(bins) == perf.RELIABILITY_BINS
    assert sum(b["n"] for b in bins) == 600
    assert 0.0 <= s["reliability"]["ece"] <= 1.0


def test_output_is_aggregate_only_and_valid_json():
    y, z = synthetic()
    s = perf.summarize(y, z, iters=50)
    text = json.dumps(s, allow_nan=False)  # no NaN sneaks in
    # Nothing in the export is per-stay: no list is as long as the sample.
    def lists(o):
        if isinstance(o, list):
            yield o
            for v in o:
                yield from lists(v)
        elif isinstance(o, dict):
            for v in o.values():
                yield from lists(v)
    assert all(len(lst) < 100 for lst in lists(json.loads(text)))


@pytest.mark.parametrize(
    "labels, scores",
    [([1, 1, 1], [0.1, 0.2, 0.3]), ([0, 2, 1], [0.1, 0.2, 0.3]), ([], [])],
)
def test_rejects_unusable_input(labels, scores):
    with pytest.raises(ValueError):
        perf.summarize(labels, scores, iters=10)
