"""Pneumonia-48h task registration, model/data wiring and lineage checks."""

from __future__ import annotations

from pathlib import Path

from types import SimpleNamespace

import pandas as pd
import pytest

from tools.pv import manifest, round3, run
from tools.pv.check_weights import model_args
from tools.pv.evaluate import TARGET_CLASS
from tools.pv.medpatch_bridge import build_loaders, parse_args
from tools.pv.paper_scripts import (
    READERS_FOR_TASK,
    TASKS,
    build_argv,
    canonical_task,
    refuse_reader,
    round3_argv,
    script_path,
)
from tools.pv.prepare_lists import EXPECTED
from tools.pv.r3_preflight import split_counts
from tools.synthetic.make_virtual_dataset import PNEUMONIA, generate_pneumonia48h

TASK = "pneumonia-48h"
BIOBERT = "dmis-lab/biobert-v1.1"


@pytest.fixture
def repo_state(tmp_path, monkeypatch):
    monkeypatch.setenv("PV_MANIFEST", str(tmp_path / "manifest.csv"))
    monkeypatch.setenv("RUNS_ROOT", str(tmp_path / "runs"))
    return tmp_path


def add_row(root, stage, reader, task=TASK, data="virtual"):
    path = root / f"{stage}-{reader}-{task}.pth.tar"
    path.write_bytes(f"{stage}|{reader}|{task}".encode())
    return manifest.append_row({
        "id": manifest.next_id(stage, reader),
        "stage": stage,
        "reader": reader,
        "task": task,
        "data": data,
        "file_path": path.as_posix(),
        "sha256": manifest.sha256_file(path),
        "bert_model_name": BIOBERT if reader in ("rr", "dn") else "",
    })


def getflag(argv, flag):
    return argv[argv.index(flag) + 1]


def test_registry_borrows_phenotyping_scripts_but_keeps_separate_task():
    assert TASK in TASKS
    assert canonical_task(TASK) == TASK
    assert READERS_FOR_TASK[TASK] == ("ehr", "cxr", "rr")
    for stage in ("r1", "r2", "r2b"):
        for reader in READERS_FOR_TASK[TASK]:
            assert script_path(stage, reader, TASK).parent.parent.name == "phenotyping"
            argv = build_argv(stage, reader, {
                "--task": TASK, "--labels_set": "pheno", "--num_classes": "25"
            }, task=TASK)
            assert getflag(argv, "--task") == TASK
            assert getflag(argv, "--labels_set") == "pheno"
            assert getflag(argv, "--num_classes") == "25"
    with pytest.raises(ValueError, match="outside the first 48-hour prediction window"):
        refuse_reader("dn", TASK)


def test_manifest_lineage_refuses_phenotyping_parent(repo_state):
    parent = add_row(repo_state, "r1", "ehr", task="phenotyping")
    with pytest.raises(manifest.ManifestError, match="Mixing tasks is refused"):
        manifest.verify_parent(parent, "ehr", "virtual", expected_stage="r1", task=TASK)
    own = add_row(repo_state, "r1", "ehr", task=TASK)
    assert manifest.verify_parent(own, "ehr", "virtual", expected_stage="r1", task=TASK).is_file()


def test_round2_plan_uses_own_task_labels_and_ihm_normalizer(repo_state, tmp_path):
    root = tmp_path / "virtual-pneumonia48"
    root.mkdir()
    (root / "README.md").write_text("SYNTHETIC")
    (root / "ehr").mkdir()
    parent = add_row(repo_state, "r1", "ehr")
    args = run.build_parser().parse_args([
        "r2", "--reader", "ehr", "--task", TASK, "--data", "virtual",
        "--data-root", str(root),
    ])
    plan = run.plan(args)
    argv = plan["argv"]
    assert plan["task"] == TASK
    assert getflag(argv, "--task") == TASK
    assert getflag(argv, "--labels_set") == "pheno"
    assert getflag(argv, "--num_classes") == "25"
    assert getflag(argv, "--normalizer_state").endswith("ihm_ts1.0.virtual.normalizer")
    assert plan["parent_id"] == parent["id"]
    assert TASK in plan["save_dir"]


def test_round3_plan_uses_three_matching_parents_and_no_dn(repo_state, tmp_path):
    root = tmp_path / "virtual-r3"
    root.mkdir()
    (root / "README.md").write_text("SYNTHETIC")
    (root / "ehr").mkdir()
    rows = {reader: add_row(repo_state, "r2b", reader) for reader in READERS_FOR_TASK[TASK]}
    args = round3.build_parser().parse_args([
        "--task", TASK, "--data", "virtual", "--data-root", str(root),
    ])
    plan = round3.plan(args)
    argv = plan["argv"]
    assert plan["task"] == TASK
    assert plan["parent_id"] == ";".join(rows[r]["id"] for r in READERS_FOR_TASK[TASK])
    assert getflag(argv, "--task") == TASK
    assert getflag(argv, "--labels_set") == "pheno"
    assert getflag(argv, "--num_classes") == "25"
    assert getflag(argv, "--modalities") == "EHR-CXR-RR"
    assert "--load_dn" not in argv
    assert "--dn_confidence_threshold" not in argv
    assert TASK in plan["save_dir"]
    assert TASK in str(plan["cache_dir"])
    assert round3.TARGET[TASK] == 21
    assert round3.TARGET_NAME[TASK] == "pneumonia"


def test_round3_builder_drops_dn_options():
    argv = round3_argv(TASK, {
        "--fusion_type": "c-msma",
        "--modalities": "EHR-CXR-RR",
        "--task": TASK,
        "--labels_set": "pheno",
        "--num_classes": "25",
        "--load_ehr": "ehr.pth",
        "--load_cxr": "cxr.pth",
        "--load_rr": "rr.pth",
    })
    assert getflag(argv, "--modalities") == "EHR-CXR-RR"
    assert "--load_dn" not in argv
    assert "--dn_confidence_threshold" not in argv


def test_preflight_does_not_count_discharge_notes_for_pneumonia48():
    frame = pd.DataFrame({
        "dicom_id": ["d1", ""],
        "radiology_text": ["report", ""],
        "discharge_text": ["must not be counted", "also ignored"],
    })

    class FakeDataset:
        def __init__(self, metadata):
            self.metadata_with_labels = metadata
            self.cxr_ds = SimpleNamespace(
                filenames_to_path={"d1": "image.jpg"},
                filesnames_to_labels={"d1": 1},
            )

        def __len__(self):
            return len(self.metadata_with_labels)

    counts = split_counts(FakeDataset(frame), TASK)
    assert "dn" not in counts
    assert counts["rr"] == 1


def test_target_and_list_count_expectations_are_task_specific():
    assert TARGET_CLASS[TASK] == PNEUMONIA == 21
    assert run.METRIC_NOTE[TASK] == "metric=pneumonia (class 21), val split (48h window)"
    assert set(EXPECTED[TASK].values()) == {None}


def test_weight_model_args_keep_25_classes_for_the_new_task():
    args = model_args("ehr", TASK, "r2", None)
    assert args.task == TASK
    assert args.labels_set == "pheno"
    assert args.num_classes == 25


def test_virtual_generator_builds_a_48h_25_label_no_dn_dataset(repo_state):
    root = repo_state / "virtual"
    summary = generate_pneumonia48h(root, "smoke", seed=3)
    task_root = root / "ehr" / TASK
    assert summary["task"] == TASK
    assert summary["window_hours"] == 48.0
    assert summary["split_sizes"]["train"] > 0
    assert (root / "ehr" / "ihm_ts1.0.virtual.normalizer").is_file()
    assert all((task_root / f"{s}_listfile.csv").is_file() for s in ("train", "val", "test"))
    assert pd.read_csv(task_root / "train_listfile.csv").shape[1] == 28
    assert pd.read_csv(root / "notes" / "discharge.csv").empty
    sample = next((task_root / "train").glob("*_timeseries.csv"))
    assert pd.read_csv(sample)["Hours"].max() <= 48.0


def test_virtual_loader_emits_25_labels_and_only_48h_ehr(repo_state):
    root = repo_state / "loader"
    generate_pneumonia48h(root, "smoke", seed=5)
    overrides = {
        "--ehr_data_dir": str(root / "ehr"),
        "--cxr_data_dir": str(root / "cxr"),
        "--notes_data_dir": str(root / "notes"),
        "--normalizer_state": str(root / "ehr" / "ihm_ts1.0.virtual.normalizer"),
        "--save_dir": str(root / "_unused"),
        "--num_workers": "0",
        "--batch_size": "4",
        "--task": TASK,
        "--labels_set": "pheno",
        "--num_classes": "25",
    }
    args = parse_args(build_argv("r1", "ehr", overrides, task=TASK))
    train_dl, val_dl, test_dl = build_loaders(args)
    assert len(train_dl.dataset) and len(val_dl.dataset) and len(test_dl.dataset)
    batch = next(iter(val_dl))
    dn, labels, seq_lengths = batch[2], batch[4], batch[6]
    assert labels.shape[-1] == 25
    assert all(length <= 48 for length in seq_lengths)
    assert all(not text.strip() for text in dn)
