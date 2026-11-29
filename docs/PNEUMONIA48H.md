# Pneumonia-48h training guide

This is a separate early-pneumonia task, not a modification of the existing
in-hospital-mortality task.

- Observation window: first 48 hours after ICU admission.
- Targets: all 25 phenotype labels (`--labels_set pheno`, `--num_classes 25`).
- Reported target: pneumonia, class index 21.
- Modalities: EHR, CXR and radiology reports (RR); no discharge notes (DN).
- Manifest task value: `pneumonia-48h`, kept separate from `phenotyping`
  despite both having 25 labels.

## Prepare the real cohort

With the repository on Colab and the already-prepared EHR data on local disk:

```bash
python scripts/make_pneumonia48h.py \
  --src /content/ehr/phenotyping \
  --dst /content/ehr/pneumonia-48h
python -m tools.pv.prepare_lists --task pneumonia-48h --listfile-dir /content/ehr
```

The builder keeps stays with at least 48 hours of record, truncates the EHR
timeseries, retains the original 25 diagnosis labels, and places the task files
under `/content/ehr/pneumonia-48h`. The data pipeline filters CXR and RR by the
same 48-hour window. The task has no DN reader. The new task uses the bundled
IHM-style EHR normalizer; no manual Colab patch is required.

Listfile row counts are reported by `prepare_lists` from the built cohort. Do
not substitute the separate count of image-bearing stays for EHR split counts.

## Round 1, Round 2 and Round 2B lineage

Import/record Round 1 checkpoints under `--task pneumonia-48h`, after checking
their weights against the new 48-by-25 EHR calibration shape where applicable.
Do not register them as phenotyping parents. Then run Round 2 and Round 2B
using the normal `tools.pv` workflow; the planner selects only parents with the
exact same task value.

Example dry-runs:

```bash
python -m tools.pv.run r2 --reader ehr --task pneumonia-48h --data real \
  --ehr-data-dir /content/ehr --cxr-data-dir /content/cxr \
  --notes-data-dir /content/notes --dry-run
python -m tools.pv.run r2b --reader ehr --task pneumonia-48h --data real \
  --ehr-data-dir /content/ehr --cxr-data-dir /content/cxr \
  --notes-data-dir /content/notes --dry-run
```

Repeat for CXR and RR. DN is deliberately refused.

## Round 3 checks

Run the preflight first. It checks that there is exactly one task-matched R2B
parent per reader, verifies parent hashes and strict tensor loading, confirms
data/metadata alignment and missing-image handling, and estimates cache space.

```bash
python -m tools.pv.r3_preflight --task pneumonia-48h --data real \
  --ehr-data-dir /content/ehr --cxr-data-dir /content/cxr \
  --notes-data-dir /content/notes
python -m tools.pv.run r3 --task pneumonia-48h --data real \
  --ehr-data-dir /content/ehr --cxr-data-dir /content/cxr \
  --notes-data-dir /content/notes --dry-run
```

The Round 3 planner uses the phenotyping fusion script only as a source of
25-class hyperparameters, then overrides the task and modalities to
`pneumonia-48h` and `EHR-CXR-RR`. It removes the DN load and confidence
threshold. The recorded metric is pneumonia class 21. Round 3's cache is stored
under its own `pneumonia-48h` directory and fingerprints the task and parents.

## Synthetic verification

Before using real checkpoints or data, exercise the CLI and loader with
synthetic data:

```bash
python -m tools.synthetic.make_virtual_dataset --task pneumonia-48h --preset smoke
python -m pytest -q tests/test_pneumonia48h_tools.py tests/test_round3_tools.py
```

Synthetic metrics are plumbing checks only and must never be reported as
clinical performance.
