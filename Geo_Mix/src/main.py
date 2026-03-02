"""Main entry point for GeoMix."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="GeoMix: Geometry-Aware AVSR")
    parser.add_argument(
        "mode",
        choices=["train", "evaluate", "inference"],
        help="Execution mode: train, evaluate, or inference.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/base.yaml",
        help="Path to configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (for evaluation/inference).",
    )

    args = parser.parse_args()

    if args.mode == "train":
        from train import main as train_main
        train_main(args.config)
    elif args.mode == "evaluate":
        from evaluate import main as eval_main
        eval_main(args.config, args.checkpoint)
    elif args.mode == "inference":
        from inference import main as infer_main
        infer_main(args.config, args.checkpoint)


if __name__ == "__main__":
    main()
