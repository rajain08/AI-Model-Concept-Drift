"""Evaluate a saved Drift-Triggered LoRA adapter on held-out UCI & Super SMS test splits without retraining.

Supports loading an adapter directly from:
  - A downloaded GitHub Release ZIP archive (e.g. `lora_adapter_seed29822.zip`)
  - An extracted adapter folder containing `adapter_model.pt` (and `adapter_config.json`)
  - A direct path to `adapter_model.pt`

Leaves `scripts/train_lora.py` unmodified so frozen benchmark code hashes remain intact.

Usage:
    # Fast smoke check on 16 messages per test split:
    python scripts/evaluate_lora_adapter.py \
        --eval-only \
        --adapter-path lora_adapter_seed29822.zip \
        --limit 16 \
        --output-dir results/lora_eval_smoke

    # Full held-out evaluation (1,031 UCI test + 2,000 Super SMS test):
    python scripts/evaluate_lora_adapter.py \
        --eval-only \
        --adapter-path lora_adapter_seed29822.zip \
        --output-dir results/lora_eval_seed29822
"""

import argparse
import csv
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

MPL_CACHE = Path(tempfile.gettempdir()) / "matplotlib_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_adapted import (
    DEFAULT_MODEL,
    FALLBACK_UNGATED_MODEL,
    ID2LABEL,
    LABEL2ID,
    apply_decision_threshold,
    calculate_classification_metrics,
    detect_device,
    empty_device_cache,
    format_input_text,
    get_hardware_description,
    read_csv,
    sha256_file,
    sync_device,
    write_json,
)
from train_lora import DEFAULT_TARGET_MODULES, inject_lora_adapters


def resolve_adapter_files(adapter_path: Path, temp_ctx: tempfile.TemporaryDirectory) -> tuple[Path, dict]:
    """Locate `adapter_model.pt` and `adapter_config.json` from a zip, directory, or `.pt` file."""
    adapter_path = Path(adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter path not found: {adapter_path}")

    if adapter_path.is_file() and adapter_path.suffix.lower() == ".zip":
        extract_dir = Path(temp_ctx.name) / "extracted_adapter"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(adapter_path, "r") as zf:
            zf.extractall(extract_dir)
        weights_candidates = list(extract_dir.rglob("adapter_model.pt"))
        if not weights_candidates:
            raise FileNotFoundError(f"No adapter_model.pt found inside zip archive: {adapter_path}")
        weights_path = weights_candidates[0]
        config_path = weights_path.parent / "adapter_config.json"
    elif adapter_path.is_dir():
        weights_path = adapter_path / "adapter_model.pt"
        if not weights_path.exists():
            nested = adapter_path / "lora_adapter" / "adapter_model.pt"
            if nested.exists():
                weights_path = nested
        if not weights_path.exists():
            raise FileNotFoundError(f"Missing adapter_model.pt in directory: {adapter_path}")
        config_path = weights_path.parent / "adapter_config.json"
    elif adapter_path.is_file() and adapter_path.suffix.lower() == ".pt":
        weights_path = adapter_path
        config_path = adapter_path.parent / "adapter_config.json"
    else:
        raise ValueError(
            f"Unsupported --adapter-path: {adapter_path}. "
            "Pass a .zip release archive, an adapter directory, or adapter_model.pt."
        )

    default_config = {
        "lora_r": 16,
        "lora_alpha": 32.0,
        "lora_dropout": 0.05,
        "target_modules": list(DEFAULT_TARGET_MODULES),
    }
    if config_path.exists():
        loaded_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        default_config.update(loaded_cfg)

    # Auto-detect saved decision threshold from adjacent config/metadata if present
    detected_threshold = None
    for candidate in (
        config_path,
        weights_path.parent / "run_config.json",
        weights_path.parent.parent / "run_config.json",
        weights_path.parent / "metrics.json",
        weights_path.parent.parent / "metrics.json",
    ):
        if candidate.exists():
            try:
                blob = json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
            for key in ("decision_threshold", "calibrated_threshold"):
                if isinstance(blob.get(key), (int, float)):
                    detected_threshold = float(blob[key])
                    break
            if detected_threshold is None and isinstance(blob.get("compute"), dict):
                val = blob["compute"].get("calibrated_threshold")
                if isinstance(val, (int, float)):
                    detected_threshold = float(val)
            if detected_threshold is not None:
                break
    default_config["detected_threshold"] = detected_threshold

    return weights_path, default_config


def write_predictions_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["message_id", "label", "prediction", "spam_probability"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def load_heldout_splits(uci_path: Path, super_path: Path, limit: int = 0) -> tuple[list[dict], list[dict]]:
    if not uci_path.exists() or not super_path.exists():
        raise FileNotFoundError(
            f"Missing processed datasets ({uci_path}, {super_path}). "
            "Run `python scripts/clean_and_split.py` (or `python scripts/run_data_pipeline.py`) first."
        )
    uci_test = [r for r in read_csv(uci_path) if r.get("split") == "test"]
    super_test = [r for r in read_csv(super_path) if r.get("split") == "test"]
    if limit > 0:
        uci_test = uci_test[:limit]
        super_test = super_test[:limit]
    return uci_test, super_test


def evaluate_adapter(args) -> dict:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    temp_ctx = tempfile.TemporaryDirectory(prefix="lora_eval_")
    try:
        weights_path, adapter_cfg = resolve_adapter_files(args.adapter_path, temp_ctx)
        adapter_sha256 = sha256_file(weights_path)
        adapter_size_mb = round(weights_path.stat().st_size / (1024 ** 2), 2)
        if args.threshold is None:
            args.threshold = (
                adapter_cfg["detected_threshold"]
                if adapter_cfg.get("detected_threshold") is not None
                else 0.5
            )

        uci_test, super_test = load_heldout_splits(args.uci_path, args.super_path, limit=args.limit)

        device = detect_device(None if args.device == "auto" else args.device)
        hw_info = get_hardware_description(device)
        print(f"Accelerator selected: {device} ({hw_info['gpu_name']})")
        print(f"Adapter weights: {weights_path} ({adapter_size_mb:.2f} MiB, sha256={adapter_sha256[:12]}...)")
        print(
            f"Adapter config: r={adapter_cfg['lora_r']}, alpha={adapter_cfg['lora_alpha']}, "
            f"dropout={adapter_cfg['lora_dropout']}, threshold={args.threshold}, modules={adapter_cfg['target_modules']}"
        )

        model_dtype = torch.float32
        if args.bf16 and device.type in ("cuda", "mps"):
            model_dtype = torch.bfloat16
        elif args.fp16 and device.type == "cuda":
            model_dtype = torch.float16

        hf_token = args.hf_token or os.environ.get("HF_TOKEN")
        resolved_model_name = args.model_name
        print(f"Loading base model: {resolved_model_name} (dtype={model_dtype}) ...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                resolved_model_name,
                revision=args.model_revision,
                token=hf_token,
                trust_remote_code=False,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                resolved_model_name,
                revision=args.model_revision,
                num_labels=2,
                id2label=ID2LABEL,
                label2id=LABEL2ID,
                dtype=model_dtype,
                token=hf_token,
                trust_remote_code=False,
                low_cpu_mem_usage=True,
            )
        except OSError as exc:
            err_msg = str(exc).lower()
            if (
                ("gated repo" in err_msg or "401" in err_msg or "unauthorized" in err_msg)
                and resolved_model_name != FALLBACK_UNGATED_MODEL
            ):
                print(f"   [Note] '{resolved_model_name}' is gated; falling back to '{FALLBACK_UNGATED_MODEL}'.")
                resolved_model_name = FALLBACK_UNGATED_MODEL
                tokenizer = AutoTokenizer.from_pretrained(resolved_model_name, trust_remote_code=False)
                model = AutoModelForSequenceClassification.from_pretrained(
                    resolved_model_name,
                    num_labels=2,
                    id2label=ID2LABEL,
                    label2id=LABEL2ID,
                    dtype=model_dtype,
                    trust_remote_code=False,
                    low_cpu_mem_usage=True,
                )
            else:
                raise

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tokenizer.pad_token_id
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

        lora_info = inject_lora_adapters(
            model,
            r=int(adapter_cfg["lora_r"]),
            lora_alpha=float(adapter_cfg["lora_alpha"]),
            lora_dropout=float(adapter_cfg["lora_dropout"]),
            target_modules=tuple(adapter_cfg["target_modules"]),
        )

        # Load saved trainable adapter & classification head weights strictly
        try:
            adapter_state = torch.load(weights_path, map_location="cpu", weights_only=True)
        except TypeError:
            adapter_state = torch.load(weights_path, map_location="cpu")

        expected_trainable = {
            name for name, param in model.named_parameters() if param.requires_grad
        }
        loaded_keys = set(adapter_state.keys())
        missing_trainable = sorted(expected_trainable - loaded_keys)
        unexpected_keys = sorted(loaded_keys - expected_trainable)
        if missing_trainable or unexpected_keys:
            raise ValueError(
                f"Adapter weight mismatch! Missing trainable keys: {missing_trainable[:5]} ({len(missing_trainable)}), "
                f"Unexpected keys: {unexpected_keys[:5]} ({len(unexpected_keys)})"
            )

        converted_state = {
            k: v.to(dtype=model_dtype) for k, v in adapter_state.items()
        }
        model.load_state_dict(converted_state, strict=False)
        del adapter_state, converted_state

        empty_device_cache(device)
        model.to(device)
        model.eval()
        print(f"Loaded {len(expected_trainable)} adapter & classifier tensors cleanly onto {device}.")

        class SMSDataset(Dataset):
            def __init__(self, rows: list[dict]):
                self.rows = rows

            def __len__(self) -> int:
                return len(self.rows)

            def __getitem__(self, idx: int) -> dict:
                r = self.rows[idx]
                return {
                    "message_id": r["message_id"],
                    "text": format_input_text(r["text"]),
                    "label_str": r["label"].strip().lower(),
                    "label": LABEL2ID[r["label"].strip().lower()],
                }

        def collate_batch(batch: list[dict]) -> dict:
            encoded = tokenizer(
                [b["text"] for b in batch],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            return {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
                "message_ids": [b["message_id"] for b in batch],
                "label_strs": [b["label_str"] for b in batch],
            }

        def score_split(name: str, rows: list[dict]) -> tuple[list[dict], dict, float]:
            loader = DataLoader(
                SMSDataset(rows),
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=collate_batch,
            )
            records = []
            sync_device(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                for batch in loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    probs = torch.softmax(outputs.logits.float(), dim=-1)
                    for i in range(len(batch["message_ids"])):
                        spam_prob = float(probs[i, 1].item())
                        records.append({
                            "message_id": batch["message_ids"][i],
                            "label": batch["label_strs"][i],
                            "prediction": ID2LABEL[1 if spam_prob >= args.threshold else 0],
                            "spam_probability": spam_prob,
                        })
                    del input_ids, attention_mask, outputs, probs
            sync_device(device)
            elapsed = time.perf_counter() - t0
            cal_records = apply_decision_threshold(records, args.threshold)
            metrics = calculate_classification_metrics(cal_records)
            metrics["threshold"] = args.threshold
            metrics["eval_seconds"] = round(elapsed, 2)
            metrics["inference_latency_ms_per_message"] = (
                round(1000.0 * elapsed / len(cal_records), 3) if cal_records else None
            )
            print(
                f"  [{name}] n={metrics['total']} | F1={metrics['f1']:.2%} | "
                f"Acc={metrics['accuracy']:.2%} | Prec={metrics['precision']:.2%} | "
                f"Rec={metrics['recall']:.2%} | FPR={metrics['false_positive_rate']:.2%} | "
                f"PR-AUC={metrics.get('pr_auc', 0.0):.4f} | {elapsed:.1f}s"
            )
            return cal_records, metrics, elapsed

        print("\nEvaluating held-out test sets (no training performed)...")
        uci_records, uci_metrics, uci_sec = score_split("uci_test", uci_test)
        super_records, super_metrics, super_sec = score_split("super_sms_test", super_test)

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_predictions_csv(out_dir / "uci_test_predictions.csv", uci_records)
        write_predictions_csv(out_dir / "super_sms_test_predictions.csv", super_records)

        summary = {
            "mode": "eval_only",
            "adapter_path": str(args.adapter_path),
            "adapter_sha256": adapter_sha256,
            "adapter_size_mb": adapter_size_mb,
            "model_name": resolved_model_name,
            "model_revision": args.model_revision,
            "threshold": args.threshold,
            "limit": args.limit,
            "lora_config": lora_info,
            "hardware": {
                **hw_info,
                "dtype": str(model_dtype).replace("torch.", ""),
                "uci_test_eval_seconds": round(uci_sec, 2),
                "super_sms_test_eval_seconds": round(super_sec, 2),
                "total_eval_seconds": round(uci_sec + super_sec, 2),
            },
            "results": {
                "uci_test": uci_metrics,
                "super_sms_test": super_metrics,
            },
        }
        write_json(out_dir / "metrics.json", summary)
        print(f"\nSaved evaluation metrics and predictions to: {out_dir}")
        return summary
    finally:
        temp_ctx.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        default=True,
        help="Evaluation-only mode (default; accepted for CLI compatibility).",
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        required=True,
        help="Path to downloaded adapter .zip, extracted adapter folder, or adapter_model.pt.",
    )
    parser.add_argument("--uci-path", type=Path, default=Path("data/processed/uci_messages.csv"))
    parser.add_argument("--super-path", type=Path, default=Path("data/processed/super_messages.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/lora_eval"))
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", type=str, default=None)
    parser.add_argument("--hf-token", type=str, default=None)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Spam probability threshold (defaults to saved run_config/metrics threshold, else 0.5).",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap per split for fast smoke checks.")
    args = parser.parse_args()
    evaluate_adapter(args)


if __name__ == "__main__":
    main()
