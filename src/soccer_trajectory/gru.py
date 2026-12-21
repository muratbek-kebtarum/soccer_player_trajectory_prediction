"""Command-line entry point for preparing, training, and evaluating the GRU."""

import argparse
from pathlib import Path

from .gru_data import lock_split, prepare_matches
from .gru_training import check, evaluate, train


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="cache detected player windows")
    prepare.add_argument("--raw", type=Path, required=True)
    prepare.add_argument("--cache", type=Path, required=True)
    prepare.add_argument("--match", action="append", default=[], metavar="ID")

    split = commands.add_parser("split", help="lock the 10/2/4/4 match split")
    split.add_argument("--cache", type=Path, required=True)
    split.add_argument("--out", type=Path, required=True)
    split.add_argument("--seed", type=int, default=42)

    preflight = commands.add_parser("check", help="run an untrained forward pass")
    preflight.add_argument("--device", choices=("cpu", "cuda"), default="cuda")

    training = commands.add_parser("train", help="fit the GRU on a CUDA GPU")
    training.add_argument("--cache", type=Path, required=True)
    training.add_argument("--split", type=Path, required=True)
    training.add_argument("--run", type=Path, required=True)
    training.add_argument("--epochs", type=positive_int, default=200)
    training.add_argument("--batch-size", type=positive_int, default=128)
    training.add_argument("--patience", type=positive_int, default=None)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--max-train-windows", type=positive_int, help="cap an optional pilot")
    training.add_argument("--resume", action="store_true")
    training.set_defaults(action=train)

    evaluation = commands.add_parser("evaluate", help="calibrate and score held-out matches")
    evaluation.add_argument("--cache", type=Path, required=True)
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--batch-size", type=positive_int, default=128)
    evaluation.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    evaluation.set_defaults(action=evaluate)

    args = parser.parse_args()
    if args.command == "prepare":
        if any(not match_id.isdecimal() for match_id in args.match):
            parser.error("--match expects a numeric SkillCorner match ID")
        prepare_matches(args.raw, args.cache, args.match)
    elif args.command == "split":
        lock_split(args.cache, args.out, args.seed)
    elif args.command == "check":
        check(args.device)
    else:
        args.action(args)


if __name__ == "__main__":
    main()
