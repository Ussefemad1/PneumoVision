"""Write SYNTHETIC, randomly initialised Round 3 runs for exercising the stack.

    python scripts/make_fake_runs.py <out-dir> [<readers-dir>]   # e.g. checkpoints/round3

Builds one CMSMAFusion per task with the real architecture (LSTM, BioBERT and
ViT-small for mortality; LSTM, RAD-DINO and BioBERT + LoRA for pneumonia-48h;
from the pretrained caches) and random fusion weights, saves it as
<out-dir>/{mortality,pneumonia-48h}/fake.pth.tar with a run.json in the model
track's shape (argv, manifest_row.sha256). The service loads them exactly as
the real runs, so memory and latency are representative -- the numbers they
produce are meaningless. Never copy these to a demo server.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BERT = "dmis-lab/biobert-v1.1"

_COMMON = [
    "--mode", "train", "--batch_size", "16", "--lr", "0.001",
    "--ehr_encoder", "lstm", "--text_encoder", "biobert",
    "--classifier", "mlp", "--loss", "bce", "--output_dim", "512", "--output_dim_cxr", "512",
    "--output_dim_rr", "512", "--fusion_type", "c-msma", "--data_pairs", "partial",
    "--ehr_confidence_threshold", "0.75", "--cxr_confidence_threshold", "0.75",
    "--rr_confidence_threshold", "0.75", "--bert_model_name", BERT,
]  # fmt: skip
#: Shaped like the real r3 runs' argv, parents and save_dir included.
ARGV = {
    "mortality": [
        *_COMMON, "--cxr_encoder", "vit_small_patch16_384", "--num_classes", "1", "--modalities", "EHR-CXR-RR",
        "--task", "in-hospital-mortality", "--labels_set", "mortality",
        "--load_ehr", "/content/drive/r2b-ehr.pth.tar", "--load_cxr", "/content/drive/r2b-cxr.pth.tar",
        "--load_rr", "/content/drive/r2b-rr.pth.tar", "--ehr_data_dir", "/content/ehr",
        "--save_dir", "/content/drive/r3/r3-fusion-901", "--resume", "--epochs", "100",
    ],
    # As the real pneumonia-48h r3-fusion-001: RAD-DINO mean pooling, LoRA
    # BioBERT with masked pooling, no discharge notes.
    "pneumonia": [
        *_COMMON, "--num_classes", "25", "--modalities", "EHR-CXR-RR",
        "--task", "pneumonia-48h", "--labels_set", "pheno", "--output_dim_dn", "512",
        "--cxr_encoder", "rad-dino", "--use_cls_token", "mean",
        "--text_pooling", "masked", "--text_lora_rank", "8", "--text_lora_alpha", "16.0",
        "--text_lora_dropout", "0.1", "--text_max_chunks", "4",
        "--load_ehr", "/content/drive/a.pth.tar", "--load_cxr", "/content/drive/b.pth.tar",
        "--load_rr", "/content/drive/c.pth.tar",
        "--normalizer_state", "/content/PneumoVision/medpatch/normalizers/ihm_ts1.0.input_str_previous.start_time_zero.normalizer",
        "--save_dir", "/content/drive/r3/r3-fusion-902", "--resume", "--epochs", "100",
    ],
}  # fmt: skip
FOLDER = {"mortality": "mortality", "pneumonia": "pneumonia-48h"}
RUN_ID = {"mortality": "r3-fusion-901", "pneumonia": "r3-fusion-902"}


def build(task: str, device: str = "cpu"):
    """(args, model) for a fake run, built as MSMA_Trainer builds it."""
    import torch
    from arguments import args_parser  # type: ignore[import-not-found]
    from models.cxr_models import CXR_encoder  # type: ignore[import-not-found]
    from models.ehr_models import EHR_encoder  # type: ignore[import-not-found]
    from models.fusion import Fusion  # type: ignore[import-not-found]
    from models.text_models import Text_encoder  # type: ignore[import-not-found]

    from app.fusion import clean_argv

    args = args_parser().parse_args(clean_argv(ARGV[task]))
    torch.manual_seed(7 if task == "mortality" else 11)
    model = Fusion(args, EHR_encoder(args), CXR_encoder(args), Text_encoder(args, device)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("_temperature"):
                p.uniform_(0.5, 1.5)  # learned per-position temperatures
            elif name.endswith("weights"):
                p.normal_(0.0, 1.0)  # late-fusion α logits
    return args, model


def write_run(task: str, args, model, out: Path) -> Path:
    import torch

    from app.fusion import sha256_file

    folder = out / FOLDER[task]
    folder.mkdir(parents=True, exist_ok=True)
    ckpt = folder / f"best_checkpoint_0.001_{args.task}_c-msma_{args.modalities}_partial.pth.tar"
    torch.save({"epoch": 3, "state_dict": model.state_dict(), "best_head": "late"}, ckpt)
    run = {
        "id": RUN_ID[task],
        "stage": "r3",
        "fusion_type": "c-msma",
        "data": "synthetic-random-weights",
        "bert_model_name": BERT,
        "argv": ARGV[task],
        "manifest_row": {"id": RUN_ID[task], "sha256": sha256_file(ckpt), "bert_model_name": BERT},
    }
    (folder / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return ckpt


def share_bert(models: dict[str, Any]) -> None:
    """Start both fake runs from the same BioBERT, as the real runs do: the
    mortality BERT is the frozen BioBERT, the pneumonia one the same BioBERT
    with LoRA adapters (its query/value layers wrapped), so only the base
    weights are copied and the adapters stay the run's own."""
    import torch

    source = models["mortality"].text_model.bert.state_dict()
    target = models["pneumonia"].text_model.bert
    own = target.state_dict()
    mapped = {}
    for key in own:
        base = key.replace(".base.", ".")
        if base in source and source[base].shape == own[key].shape:
            mapped[key] = source[base]
    with torch.no_grad():
        target.load_state_dict({**own, **mapped})


def write_fake_readers(models: dict[str, Any], out: Path, seed: int = 3) -> Path:
    """Fake Round 1 reader checkpoints in the readers layout under ``out``:
    each reuses its fake run's encoder (as the real Round 3 runs reuse the
    Round 1 readers' encoders, F2) with a random classifier head of its own."""
    import torch
    from arguments import args_parser  # type: ignore[import-not-found]
    from models.fusion import Fusion  # type: ignore[import-not-found]

    from app.readers import _COMMON_ARGS, READERS

    torch.manual_seed(seed)
    for spec in READERS:
        run = models[spec.task]
        args = args_parser().parse_args([*spec.args, *_COMMON_ARGS])
        encoders = {
            "ehr": (run.ehr_model, None, None),
            "cxr": (None, run.cxr_model, None),
            "rr": (None, None, run.text_model),
            "dn": (None, None, run.text_model),
        }[spec.modality]
        reader = Fusion(args, *encoders).eval()
        with torch.no_grad():
            for p in getattr(reader.fusion_model, f"{spec.modality}_classifier").parameters():
                p.normal_(0.0, 0.5)
        other = {"rr": "fc_dn", "dn": "fc_rr"}.get(spec.modality)
        state = {k: v for k, v in reader.state_dict().items() if not (other and f".{other}." in k)}
        path = out / spec.checkpoint
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": 1, "state_dict": state}, path)
    return out


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    here = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(here))
    import os

    env_root = os.environ.get("MEDPATCH_ROOT")
    medpatch = Path(env_root) if env_root else here.parent.parent / "medpatch"
    sys.path.insert(0, str(medpatch))
    out = Path(sys.argv[1])
    built = {task: build(task) for task in ("mortality", "pneumonia")}
    models = {task: model for task, (_, model) in built.items()}
    share_bert(models)
    for task, (args, model) in built.items():
        ckpt = write_run(task, args, model, out)
        print(f"{task}: {ckpt} ({ckpt.stat().st_size / 2**20:.0f} MiB, random weights)")
    if len(sys.argv) == 3:
        # Optional: fake Round 1 readers in <readers-dir>, and their heads
        # extracted into <out-dir>/reader_heads.pt, as tools/pv/extract_reader_heads.py does.
        from app import reader_heads

        readers_dir = write_fake_readers(models, Path(sys.argv[2]))
        manifest = reader_heads.extract(readers_dir, out)
        print(f"reader heads: {out / reader_heads.HEADS_FILE} (sha256 {manifest['sha256'][:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
