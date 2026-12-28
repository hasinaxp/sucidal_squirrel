#!/usr/bin/env python3
"""Type a question about the trades, get SQL. Leave with Ctrl-D, Ctrl-C or "exit".

Usage:
    python3 cli.py
    python3 cli.py -m other/model.pt
    python3 cli.py -m masked_checkpoints/model.pt    # a model trained on masked.csv; needs the tagger of tagger.py
"""
import argparse
from pathlib import Path

try:
    import readline  # noqa: F401  (arrow keys and history in input())
except ImportError:
    pass
import torch

from generate import fill_dates
from tagger import DEFAULT, Reader, fill, knows_handles
from train import END_ID, encode_prompt, load

HERE = Path(__file__).resolve().parent


def latest_model(folder):
    """The newest saved model; the training state contains the model as well."""
    found = [p for p in (folder / "model.pt", folder / "training_state.pt") if p.exists()]
    return max(found, key=lambda p: p.stat().st_mtime, default=folder / "model.pt")


def main():
    parser = argparse.ArgumentParser(description="Interactive natural language -> SQL.")
    parser.add_argument("-m", "--model", type=Path, help="default: the newest one in checkpoints/")
    parser.add_argument("-t", "--tagger", type=Path, default=DEFAULT, help="for a model trained on masked.csv")
    parser.add_argument("--cpu", action="store_true", help="do not use the GPU")
    args = parser.parse_args()
    args.model = args.model or latest_model(HERE / "checkpoints")
    if not args.model.exists():
        parser.error(f"{args.model} does not exist; run train.py first")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, tokenizer, checkpoint = load(args.model, device)
    model.eval()
    trained = f" after {checkpoint['step']} training steps" if "step" in checkpoint else ""
    print(f"Loaded {args.model}{trained}, on {device}. Ask about the trades, or type exit.")
    reader = None
    if knows_handles(tokenizer):
        if args.tagger.exists():
            reader = Reader(args.tagger, torch.device("cpu"))
        else:
            print(f"This model needs handles such as ${{number_1}} for the values: there is no tagger in {args.tagger} yet")
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("exit", "quit"):
            break
        if not text:
            continue
        try:
            if reader:
                text, values, notes = reader.mask([text])[0]
                print(f"-- {text}")
                for typed, handle, value, how in notes:
                    print(f"--   {handle}: {typed}" + (f" ({how})" if value is None else f" -> {value}" if value != typed else ""))
            answer = model.generate([encode_prompt(tokenizer, text)], END_ID)[0]
        except ValueError as error:
            print(f"Too long: {error}")
            continue
        except KeyboardInterrupt:
            print("(stopped)")
            continue
        sql = tokenizer.decode(answer)
        if reader:
            sql, problem = fill(sql, values)
            if problem:
                print(f"-- not finished: {problem}")
        print(sql)
        if fill_dates(sql) != sql:
            print(f"-- to run it today:\n{fill_dates(sql)}")


if __name__ == "__main__":
    main()
