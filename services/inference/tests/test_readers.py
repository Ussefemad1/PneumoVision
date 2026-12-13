"""Readers mode. Synthetic inputs only — no MIMIC data.

The input-shaping and provenance tests run everywhere. The end-to-end tests
need torch and the trained checkpoints under CHECKPOINT_DIR, and are skipped
where those are absent (CI, the Railway image).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEST_SECRET = "test-secret-at-least-16-chars"
os.environ.setdefault("INFERENCE_HMAC_SECRET", TEST_SECRET)

from app.mock import ReaderScore, build_mock_result  # noqa: E402
from app.readers import READERS, ReaderInputError, dn_text, ehr_rows, rr_text  # noqa: E402
from app.schemas import EhrInput, NoteInput, PredictRequest  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
MEDPATCH = REPO / "medpatch"
CHECKPOINTS = Path(os.environ.get("CHECKPOINT_DIR", REPO / "checkpoints"))


@pytest.fixture(scope="module")
def discretizer():
    sys.path.insert(0, str(MEDPATCH))
    from ehr_utils.preprocessing import Discretizer  # type: ignore[import-not-found]

    return Discretizer(
        timestep=1.0,
        store_masks=True,
        impute_strategy="previous",
        start_time="zero",
        config_path=str(MEDPATCH / "ehr_utils" / "resources" / "discretizer_config.json"),
    )


def window(**cells: dict[int, float | str]) -> EhrInput:
    """A 48-hour grid with values only at the given hours."""
    variables = list(cells)
    values = [[cells[v].get(h) for v in variables] for h in range(48)]
    return EhrInput(variables=variables, values=values)


# ── Inputs are shaped exactly as in training ─────────────────────────────────


def test_ehr_rows_place_each_hour_in_its_own_bin(discretizer):
    import numpy as np

    rows = ehr_rows(window(**{"Heart Rate": {0: 80, 1: 81, 47: 120}}), discretizer)
    assert [r[0] for r in rows] == ["0.5", "1.5", "47.5"]

    data, header = discretizer.transform(np.array(rows), end=48.0)
    assert data.shape == (48, 76)
    hr = header.split(",").index("Heart Rate")
    assert data[0, hr] == 80 and data[1, hr] == 81 and data[47, hr] == 120
    # Hours in between are imputed from the previous value, as in training.
    assert data[2, hr] == 81


def test_categorical_values_map_to_the_trained_strings(discretizer):
    rows = ehr_rows(
        window(
            **{
                "Glascow coma scale total": {0: 15},
                "Capillary refill rate": {0: 1},
                "Glascow coma scale eye opening": {0: "4 Spontaneously"},
            }
        ),
        discretizer,
    )
    header = discretizer._header
    assert rows[0][header.index("Glascow coma scale total")] == "15"
    assert rows[0][header.index("Capillary refill rate")] == "1.0"
    assert rows[0][header.index("Glascow coma scale eye opening")] == "4 Spontaneously"


def test_an_untrained_category_is_rejected(discretizer):
    with pytest.raises(ReaderInputError):
        ehr_rows(window(**{"Glascow coma scale eye opening": {0: "Wide awake"}}), discretizer)


def test_an_unknown_variable_is_rejected(discretizer):
    with pytest.raises(ReaderInputError):
        ehr_rows(window(**{"Shoe size": {0: 42}}), discretizer)


def test_rr_reads_radiology_reports_only_and_dn_discharge_only():
    notes = [
        NoteInput(id="a", type="radiology", text="first report"),
        NoteInput(id="b", type="nursing", text="nursing note"),
        NoteInput(id="c", type="radiology", text="second report"),
        NoteInput(id="d", type="discharge", text="summary"),
    ]
    assert rr_text(notes) == "first report second report"
    assert dn_text(notes) == "summary"
    assert rr_text([NoteInput(id="b", type="progress", text="x")]) is None


def test_every_reader_names_a_test_auroc_and_no_task_has_dn():
    assert {(r.task, r.modality) for r in READERS} == {
        ("mortality", "ehr"),
        ("mortality", "cxr"),
        ("mortality", "rr"),
        ("pneumonia", "ehr"),
        ("pneumonia", "cxr"),
        ("pneumonia", "rr"),
    }
    # The pneumonia readers are the pneumonia-48h ones (RAD-DINO, LoRA RR).
    pneumonia = {r.modality: r for r in READERS if r.task == "pneumonia"}
    assert all("pneumonia-48h" in r.args and r.output_index == 21 for r in pneumonia.values())
    assert "rad-dino" in pneumonia["cxr"].args and "mean" in pneumonia["cxr"].args
    assert "--text_lora_rank" in pneumonia["rr"].args
    assert pneumonia["ehr"].normalizer.startswith("ihm_")
    assert all(r.test_auroc is None or 0.5 < r.test_auroc < 1 for r in READERS)
    # Every reader has Youssef's confidence head (Round 2b where it exists).
    assert all(r.confidence_checkpoint for r in READERS)
    assert all(r.calibrated for r in READERS)


def test_confidence_args_switch_only_the_fusion_type():
    from app.readers import _confidence_args

    argv = ["--fusion_type", "unimodal_rr", "--task", "phenotyping"]
    assert _confidence_args(argv, True) == ["--fusion_type", "temp_c-unimodal_rr", "--task", "phenotyping"]
    assert _confidence_args(argv, False)[1] == "c-unimodal_rr"
    assert argv[1] == "unimodal_rr"  # the reader's own arguments are untouched


def test_real_token_confidences_replace_the_simulated_maps():
    req = PredictRequest(
        task="pneumonia", seed="s", ehr=window(**{"Heart Rate": {0: 90}}),
        notes=[NoteInput(id="n", type="radiology", text="synthetic")],
    )
    gammas = tuple([0.9] * 36 + [0.6] * 12)
    result = build_mock_result(req, readers={
        "ehr": ReaderScore(probability=0.3, model="EHR", test_auroc=0.8,
                           token_confidence=gammas, calibrated=True),
    })
    assert result.confidence.fraction_above.ehr == 0.75
    assert result.confidence.ehr_timesteps == list(gammas)
    assert result.sources.ehr.confidence == "calibrated"
    assert result.sources.rr.confidence is None  # simulated


def test_cxr_image_matches_the_offline_resize():
    import io as _io

    from PIL import Image

    from app.readers import cxr_image

    buffer = _io.BytesIO()
    Image.new("L", (1000, 1200), 90).save(buffer, format="PNG")
    img = cxr_image(buffer.getvalue())
    # resize.py: width 512, aspect kept; the dataset then opens it as RGB.
    assert img.size == (512, 614) and img.mode == "RGB"

    buffer = _io.BytesIO()
    Image.new("I;16", (800, 800), 3000).save(buffer, format="PNG")
    assert cxr_image(buffer.getvalue()).size == (512, 512)


# ── Provenance ───────────────────────────────────────────────────────────────


def test_reader_scores_replace_the_simulated_ones_and_are_labelled():
    req = PredictRequest(
        task="pneumonia",
        seed="s",
        ehr=window(**{"Heart Rate": {0: 90}}),
        notes=[NoteInput(id="n", type="radiology", text="synthetic")],
    )
    result = build_mock_result(
        req, readers={"rr": ReaderScore(probability=0.42, model="RR reader", test_auroc=0.859)}
    )
    assert result.unimodal.rr == 0.42
    # The headline is the plain mean of the trained scores (only RR here);
    # the simulated EHR score is left out.
    assert result.probability == 0.42
    assert result.sources.fusion == "average"
    assert result.sources.rr.kind == "trained" and result.sources.rr.test_auroc == 0.859
    assert result.sources.ehr.kind == "mock"  # sent, but no reader answered
    assert result.sources.cxr is None and result.sources.dn is None
    assert result.received.mode == "readers"


def test_mock_mode_labels_everything_mock():
    req = PredictRequest(task="mortality", seed="s", notes=[NoteInput(id="n", text="synthetic")])
    result = build_mock_result(req)
    assert result.received.mode == "mock"
    assert result.sources.fusion == "mock"
    assert result.sources.rr.kind == "mock" and result.sources.ehr is None


# ── End to end with the real checkpoints ─────────────────────────────────────

have_torch = importlib.util.find_spec("torch") is not None
have_checkpoints = all((CHECKPOINTS / r.checkpoint).is_file() for r in READERS)
needs_models = pytest.mark.skipif(
    not (have_torch and have_checkpoints), reason="needs torch and the trained checkpoints"
)


@pytest.fixture(scope="module")
def readers_client():
    from fastapi.testclient import TestClient

    from app.config import get_settings

    saved = {k: os.environ.get(k) for k in ("INFERENCE_MODE", "MEDPATCH_ROOT", "CHECKPOINT_DIR")}
    os.environ.update(
        INFERENCE_MODE="readers", MEDPATCH_ROOT=str(MEDPATCH), CHECKPOINT_DIR=str(CHECKPOINTS)
    )
    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as client:
        yield client
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    get_settings.cache_clear()


def predict(client, body: dict) -> dict:
    from app.security import compute_signature

    raw = json.dumps(body).encode()
    ts = str(int(time.time()))
    res = client.post(
        "/v1/predict",
        content=raw,
        headers={
            "content-type": "application/json",
            "X-PV-Timestamp": ts,
            "X-PV-Signature": compute_signature(TEST_SECRET, ts, raw),
        },
    )
    assert res.status_code == 200, res.text
    return res.json()


RADIOLOGY = "SYNTHETIC: new right lower lobe consolidation concerning for pneumonia."
DISCHARGE = "SYNTHETIC: treated for community-acquired pneumonia with antibiotics."


@needs_models
def test_readers_mode_scores_each_modality_with_its_trained_reader(readers_client):
    body = {
        "task": "pneumonia",
        "seed": "s",
        "ehr": window(**{"Heart Rate": {h: 100 + h for h in range(48)}}).model_dump(),
        "notes": [{"id": "r", "type": "radiology", "text": RADIOLOGY}],
    }
    out = predict(readers_client, body)
    assert out["modelVersion"] == "readers-r1+mock-fusion"
    assert out["result"]["sources"]["cxr"] is None  # no image sent
    assert out["mock"] is False
    sources = out["result"]["sources"]
    assert sources["fusion"] == "average"
    unimodal = out["result"]["unimodal"]
    for modality in ("ehr", "rr"):
        assert sources[modality]["kind"] == "trained"
        assert 0 < unimodal[modality] < 1
    assert sources["ehr"]["confidence"] == "calibrated"
    assert sources["rr"]["confidence"] == "calibrated"
    assert sources["dn"] is None
    timesteps = out["result"]["confidence"]["ehrTimesteps"]
    assert len(timesteps) == 48 and all(0.5 <= g <= 1 for g in timesteps)
    assert out["result"]["confidence"]["noteSpans"] is None
    mean = (unimodal["ehr"] + unimodal["rr"]) / 2
    assert out["result"]["probability"] == pytest.approx(mean)
    assert out["result"]["received"]["mode"] == "readers"

    # Deterministic: the same input gives the same real score.
    again = predict(readers_client, body)
    assert again["result"]["unimodal"] == out["result"]["unimodal"]


def synthetic_png() -> dict:
    import base64
    import hashlib
    import io as _io

    import numpy as np
    from PIL import Image

    yy, xx = np.mgrid[0:640, 0:560]
    arr = (120 + 60 * np.sin(xx / 40) * np.cos(yy / 55)).clip(0, 255).astype(np.uint8)
    buffer = _io.BytesIO()
    Image.fromarray(arr, "L").save(buffer, format="PNG")
    data = buffer.getvalue()
    return {
        "contentType": "image/png",
        "sha256": hashlib.sha256(data).hexdigest(),
        "dataB64": base64.b64encode(data).decode(),
    }


@needs_models
def test_readers_mode_scores_the_radiograph_with_the_cxr_reader(readers_client):
    for task in ("mortality", "pneumonia"):
        out = predict(readers_client, {"task": task, "seed": "s", "cxr": synthetic_png()})
        source = out["result"]["sources"]["cxr"]
        assert source["kind"] == "trained" and source["model"].startswith("Chest X-ray")
        assert 0 < out["result"]["unimodal"]["cxr"] < 1
        assert out["result"]["probability"] == out["result"]["unimodal"]["cxr"]
        assert out["result"]["received"]["cxr"]["width"] == 560
        # One confidence per image (CLS), so there is no patch heatmap.
        assert source["confidence"] in ("calibrated", "uncalibrated")
        assert out["result"]["confidence"]["cxrPatchGrid"] is None


@needs_models
def test_readers_mode_mortality_has_no_discharge_reader(readers_client):
    out = predict(
        readers_client,
        {"task": "mortality", "seed": "s", "notes": [{"id": "r", "type": "radiology", "text": RADIOLOGY}]},
    )
    assert out["result"]["sources"]["rr"]["kind"] == "trained"
    assert out["result"]["sources"]["rr"]["testAuroc"] == 0.73
    assert out["result"]["unimodal"]["dn"] is None


@needs_models
def test_readers_mode_rejects_an_untrained_category_with_400(readers_client):
    from app.security import compute_signature

    body = {
        "task": "mortality",
        "ehr": window(**{"Glascow coma scale eye opening": {0: "Wide awake"}}).model_dump(),
    }
    raw = json.dumps(body).encode()
    ts = str(int(time.time()))
    res = readers_client.post(
        "/v1/predict",
        content=raw,
        headers={
            "content-type": "application/json",
            "X-PV-Timestamp": ts,
            "X-PV-Signature": compute_signature(TEST_SECRET, ts, raw),
        },
    )
    assert res.status_code == 400
