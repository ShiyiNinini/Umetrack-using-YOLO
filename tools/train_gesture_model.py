"""Train an SVM or small MLP on a prepared dataset, only when invoked."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.gestures.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("svm", "mlp"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Only after model/settings are fixed: also report held-out test metrics")
    args = parser.parse_args()
    try:
        report = train(args)
        print(json.dumps({"validation_macro_f1": report["validation"]["macro_f1"],
                          "test_evaluated": report["test_evaluated"]}, indent=2))
    except (ValueError, KeyError, TypeError, OSError, ImportError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
