# EHR pipeline log (Caroll)

Running record of numbers and decisions for the thesis Data, Patient selection and Label definition chapters.
Aggregate counts only; no patient-level data belongs in this file.

## Data source

- MIMIC-IV v3.1. `patients.csv` and `admissions.csv` copied into `core/` (roadmap B3).
- v3.1 renamed `admissions.ethnicity` to `race` (33 fine-grained values).

## Cohort (extract_subjects_iv.py)

| Stage | ICU stays | Admissions | Patients |
|---|---|---|---|
| START | 94,458 | 85,242 | 65,366 |
| REMOVE ICU TRANSFERS | 94,458 | 85,242 | 65,366 |
| REMOVE MULTIPLE STAYS PER ADMIT | 77,547 | 77,547 | 60,757 |
| REMOVE PATIENTS AGE < 18 | 77,547 | 77,547 | 60,757 |

- Matches Norhan's independent count (94,458 → 77,547). Her stricter 77,534 additionally drops 13 stays
  with a null `outtime` (still in ICU at extraction); these have null length of stay and never reach a task.
- Transfer filter removes nothing: in MIMIC-IV a ward transfer creates a new stay row.
- One-stay rule drops the whole admission (`mimic3csv.filter_admissions_on_nb_icustays`), because diagnosis
  codes belong to the admission, not to a single ICU stay.
- Age filter removes nothing: MIMIC-IV ICU patients are all adults. Ages above 89 are shifted (appear ~91).

## Ethnicity

DataFusion.py only knows the 8 categories of the MIMIC-IV release the paper used. v3.1 `race` was collapsed to them
(`mimic3csv.collapse_race_to_ethnicity`): prefix WHITE / BLACK / HISPANIC / ASIAN / AMERICAN INDIAN → that group;
UNKNOWN and UNABLE TO OBTAIN kept; PATIENT DECLINED TO ANSWER → UNABLE TO OBTAIN; everything else → OTHER.
Without this, 10,045 stays (13.0%) raised a KeyError in DataFusion. Ethnicity is used for the fairness breakdown only.

| Category | Stays |
|---|---|
| WHITE | 51,435 |
| BLACK/AFRICAN AMERICAN | 8,510 |
| UNKNOWN | 6,862 |
| OTHER | 3,148 |
| HISPANIC/LATINO | 3,032 |
| ASIAN | 2,396 |
| UNABLE TO OBTAIN | 2,002 |
| AMERICAN INDIAN/ALASKA NATIVE | 162 |

## Splits

- Train/test from `split_train_and_test.py`; validation from `split_train_val.py` (bundled `valset_iv.csv`).
- No patient in two splits, in either task. Every patient with a chest x-ray is in the same split as in
  `mimic-cxr-ehr-split.csv`.
- The 48-hour clock starts at ICU admission (`intime`) for EHR, x-rays and reports (agreed with Norhan and Farida).

## Task B: phenotyping (whole stay, 25 labels)

| Split | Stays | Pneumonia |
|---|---|---|
| Train | 60,909 | 13.09% |
| Val | 4,756 | 12.83% |
| Test | 11,845 | 12.44% |

77,510 stays; 37 dropped for having no ICU measurements. Paper (older MIMIC-IV): 42,628 / 4,802 / 11,914 stays,
12.7% / 12.4% / 12.3% pneumonia. Norhan's whole-stay x-rays pair with 99.95% of her stays.

## In-hospital mortality (first 48 h, death label)

| Split | Stays | Died |
|---|---|---|
| Train | 29,171 | 13.65% |
| Val | 2,161 | 12.36% |
| Test | 5,302 | 12.58% |

Requires a stay of at least 48 h; 14 eligible stays had no measurements in the window. The label is death at any
point during the hospital admission. Norhan's 48-hour x-rays pair with 99.91% of her stays.

## Pneumonia label definition (roadmap E2/E3)

- Definition: CCS category 122 in `resources/icd_9_10_definitions_2.yaml`. Full list in `pneumonia_ccs122_codes.csv`.
- The yaml lists 120 entries, but only **109 are unique codes (62 ICD-9, 47 ICD-10)**; the rest are duplicates.
- Unmapped codes (E2): every ICD-9 code in the cohort maps. 39.7% of diagnosis rows (all ICD-10; 10,972 of 18,004
  distinct codes) are not in the yaml. Most belong to no benchmark label (e.g. history of nicotine dependence).
- **Open issue:** four ICD-10 pneumonia codes are missing from CCS 122: J13 (Streptococcus pneumoniae), J18.8 (other
  pneumonia), J12.82 (COVID-19 pneumonia, created in 2020, after the paper's data) and J12.3 (metapneumovirus).
  418 stays that carry one of them are currently labelled negative. Adding them would raise pneumonia prevalence
  from 13.09 / 12.83 / 12.44% to 13.71 / 12.95 / 12.73% (train / val / test). Not changed yet: team decision.

## Time-series data quality (open issue)

- Outlier removal is disabled, as in the paper (roadmap D3). Impossible values remain: `999999` placeholders
  (glucose, O2 saturation, pH) and typos (e.g. diastolic BP in the tens of thousands); under 0.1% of readings
  except pH.
- About 6% of pH readings are urine pH: lab items 51491 and 51094 (urine) are mapped to the blood pH channel.
- GCS total, capillary refill rate and height are 100% missing in the extracted time series.
- A normalizer refit on our train split was distorted by these values, so training keeps the paper's shipped
  normalizers (task-matched; `fusion_main.py` previously loaded the phenotyping one for every task).
- Options: blank out-of-range values at load time, and/or remove the urine pH items and re-run D3/D5.

## Stage G: EHR LSTM, phenotyping (2026-10-04)

Paper settings (`scripts/phenotyping/Unimodal/EHR.sh`): LSTM encoder, `unimodal_ehr`, 25 classes, batch 16,
lr 1e-3, up to 100 epochs with early stopping (patience 15), `--data_pairs paired` with EHR only, so every
phenotyping stay is used. Trained on a GTX 1650 Ti (about 30 min per epoch).

| Metric (test, 11,845 stays) | Ours | Paper (Table 1) |
|---|---|---|
| AUROC | 0.764 (0.752–0.775) | 0.764 (0.752–0.775) |
| AUPRC | 0.426 (0.405–0.449) | 0.423 (0.402–0.446) |

- Pneumonia label: AUROC 0.812 (0.801–0.823), AUPRC 0.398 (0.371–0.426).
- Best validation epoch 7 (val AUROC 0.761); validation declined afterwards (overfitting) and early stopping
  ended the run after epoch 22. The test uses the epoch-7 checkpoint.
- Two fixes were needed to run the paper's code with current libraries: the bootstrap confidence intervals
  (`trainers/utils.py`) and loading note files only when a note modality is used (`DataFusion.py`).

## Stage G: EHR LSTM, in-hospital mortality (2026-10-04)

Paper settings (`scripts/mortality/Unimodal/EHR.sh`): as phenotyping, with `--num_classes 1 --task in-hospital-mortality
--labels_set mortality`. About 4 min per epoch on the GTX 1650 Ti.

| Metric (test, 5,302 stays) | Ours | Paper (Table 1) |
|---|---|---|
| AUROC | 0.861 (0.846–0.875) | 0.861 (0.847–0.875) |
| AUPRC | 0.513 (0.472–0.550) | 0.523 (0.484–0.562) |

- Best validation epoch 3 (val AUROC 0.870); early stopping ended the run after epoch 18.
- Our death rate is slightly higher than the paper's (13.7% vs 12.5% in train).

## Task A: EHR LSTM, pneumonia from the first 48 h (2026-11-25)

Same settings as mortality (LSTM, `unimodal_ehr`, batch 16, lr 1e-3, patience 15, EHR only), with
`--task pneumonia-48h --num_classes 1 --labels_set mortality`. Data: 30 September build,
29,171 / 2,161 / 5,302 stays, pneumonia 18.65 / 18.23 / 17.90%.

| Metric (test, 5,302 stays) | Ours (95% CI) | Chance level |
|---|---|---|
| AUROC | 0.776 (0.760–0.791) | 0.50 |
| AUPRC | 0.430 (0.398–0.463) | 0.18 |

- Best validation epoch 3 (val AUROC 0.768, AUPRC 0.416); early stopping ended the run after epoch 18.
- No paper value exists for this task. The roadmap's 0.83–0.88 target is for the full multimodal model.
- One run, one learning rate, no seed repeats.
- The label comes from admission-level diagnosis codes, which do not give pneumonia onset. Describe this as
  prediction from the first 48 hours, not as proven early detection.
- Code: Task A uses the mortality (48 h) normalizer (`fusion_main.py`) and is not padded to 2,646 steps
  (`DataFusion.py`).
- Open: the 48 h x-ray/report window in `DataFusion.py` and the 48-step sizes in `models/fusion.py` still apply
  only to mortality. Extend both before adding other modalities, or later data can leak in.

### Correction to E2 (missing pneumonia codes)

The search covered ICD-10 J12–J18 and ICD-9 480–486 only, so "four codes missing" means at least four. Influenza
with pneumonia (J10.0x, J11.0x) and ventilator-associated pneumonia (J95.851) have not been checked.

## Task A, 25-label version (2026-11-27)

Rerun requested by the team for consistency with phenotyping: `--labels_set pheno --num_classes 25`, pneumonia is
column 21. Data rebuilt with the team's `scripts/make_pneumonia48h.py` (same stays and pneumonia labels as the
one-label build), PATCH 2 from `scripts/colab_patches.py`, ihm_ normalizer, otherwise the same settings as above.
Splits 29,171 / 2,161 / 5,302 stays.

| Metric (test, 5,302 stays) | Ours (95% CI) |
|---|---|
| Pneumonia (column 21) AUROC | 0.789 (0.773–0.803) |
| Pneumonia (column 21) AUPRC | 0.450 (0.416–0.482) |
| 25-label macro AUROC | 0.742 (0.724–0.758) |
| 25-label macro AUPRC | 0.434 (0.406–0.465) |

- Best validation epoch 7 (val macro AUROC 0.741, AUPRC 0.433); early stopping ended the run after epoch 22.
- Pneumonia is better than the one-label run (0.776 / 0.430); the CIs overlap. One run, no seed repeats.
- Fix needed: a one-sample last validation batch (2,161 = 135 x 16 + 1) crashed BCE with 25 labels
  (`MSMA_trainer.validate` now unsqueezes the prediction).
