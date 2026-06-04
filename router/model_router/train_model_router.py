"""Launch independent MLX-LM LoRA training for the model router adapter."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_BASE_MODEL = "openbmb/MiniCPM5-1B"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_ADAPTER_DIR = Path("model_router_adapter")


def build_lora_command(args: argparse.Namespace) -> list[str]:
    """Build the MLX-LM LoRA command from CLI settings."""
    command = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--model",
        str(args.model),
        "--train",
        "--data",
        str(args.data),
        "--adapter-path",
        str(args.adapter_path),
        "--iters",
        str(args.iters),
        "--batch-size",
        str(args.batch_size),
        "--num-layers",
        str(args.num_layers),
        "--learning-rate",
        str(args.learning_rate),
    ]

    if args.mask_prompt:
        command.append("--mask-prompt")
    if args.val_batches is not None:
        command.extend(["--val-batches", str(args.val_batches)])
    if args.steps_per_report is not None:
        command.extend(["--steps-per-report", str(args.steps_per_report)])
    if args.steps_per_eval is not None:
        command.extend(["--steps-per-eval", str(args.steps_per_eval)])
    if args.save_every is not None:
        command.extend(["--save-every", str(args.save_every)])
    if args.max_seq_length is not None:
        command.extend(["--max-seq-length", str(args.max_seq_length)])
    if args.resume_adapter_file is not None:
        command.extend(["--resume-adapter-file", str(args.resume_adapter_file)])
    if args.extra_args:
        command.extend(args.extra_args)

    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the independent Tier + Prompt -> Model LoRA adapter."
    )
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--adapter-path", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--mask-prompt",
        dest="mask_prompt",
        action="store_true",
        default=True,
        help="Train loss only on assistant/model-name tokens.",
    )
    parser.add_argument(
        "--no-mask-prompt",
        dest="mask_prompt",
        action="store_false",
        help="Keep MLX-LM prompt tokens in the training loss.",
    )
    parser.add_argument("--val-batches", type=int, default=None)
    parser.add_argument("--steps-per-report", type=int, default=10)
    parser.add_argument("--steps-per-eval", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--resume-adapter-file", type=Path, default=None)
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        help="Additional arguments forwarded to mlx_lm.lora after '--extra-args'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_path = args.data / "train.jsonl"
    valid_path = args.data / "valid.jsonl"
    if not train_path.exists() or not valid_path.exists():
        raise FileNotFoundError(
            f"Expected {train_path} and {valid_path}. Run `python build_dataset.py` first."
        )

    args.adapter_path.mkdir(parents=True, exist_ok=True)
    command = build_lora_command(args)
    print("Launching:", " ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
