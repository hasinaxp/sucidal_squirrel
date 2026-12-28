#!/usr/bin/env python3
"""Compare models on the same new questions: the plain model, and the tagger with the masked model.

First make questions that were not trained on (another seed than the one in config.json):
    mkdir test; python3 generate.py -n 1000 --seed 7 -o test

Then, with whatever is trained by now:
    python3 evaluate.py --plain checkpoints/model.pt
    python3 evaluate.py --masked masked_checkpoints/model.pt
    python3 evaluate.py                                        # only the tagger

An answer is right if it is the same query, whatever the order of conditions and lists.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import torch

from generate import MAIN_TABLE, companion, load_config
from tagger import DEFAULT, Reader, fill, knows_handles
from train import END_ID, Conditions, encode_prompt, load

HERE = Path(__file__).resolve().parent
TEXT = r"'(?:[^']|'')*'"
GROUPS = re.compile(r"HAVING (SUM\(CASE WHEN .+? END\) > 0) AND (SUM\(CASE WHEN .+? END\) > 0) ORDER")


def same_form(sql, conditions):
    """The query with its conditions and lists in a fixed order."""
    sql = conditions.canonical(sql.strip().rstrip(";"))
    sql = re.sub(rf"IN \(((?:{TEXT}|[^()'])*)\)", lambda m: f"IN ({', '.join(sorted(re.findall(rf'{TEXT}|[^, ]+', m[1])))})", sql)
    sql = re.sub(r"BETWEEN '(\d\d)' AND '\1'", r"= '\1'", sql)
    return GROUPS.sub(lambda m: f"HAVING {' AND '.join(sorted(m.groups()))} ORDER", sql)


def answers(model, tokenizer, texts, device):
    """The SQL for each text, "" if it is too long."""
    result, prompts = [""] * len(texts), [encode_prompt(tokenizer, text) for text in texts]
    order = sorted((i for i, p in enumerate(prompts) if len(p) < model.config.context), key=lambda i: len(prompts[i]))
    for at in range(0, len(order), 64):
        batch = order[at:at + 64]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            found = model.generate([prompts[i] for i in batch], END_ID)
        for i, ids in zip(batch, found):
            result[i] = tokenizer.decode(ids)
    return result


def report(title, right, items, show):
    print(f"{title}: {sum(right) / len(right):.1%} right of {len(right)}")
    for text, *lines in [item for item, ok in zip(items, right) if not ok][:show]:
        print("    " + "\n      ".join([text, *lines]))


def main():
    parser = argparse.ArgumentParser(description="Measure how often the final SQL is right on new questions.")
    parser.add_argument("-i", "--input", type=Path, default=HERE / "test" / "natural_languages.csv", help="new questions of generate.py")
    parser.add_argument("--training", type=Path, default=HERE / "queries.sql", help="queries to leave out, as they were trained on")
    parser.add_argument("--config", type=Path, default=companion(MAIN_TABLE.with_name("queries.sql"), "config.json"))
    parser.add_argument("--plain", type=Path, help="model trained on natural_languages.csv")
    parser.add_argument("--masked", type=Path, help="model trained on masked.csv")
    parser.add_argument("-t", "--tagger", type=Path, default=DEFAULT)
    parser.add_argument("-n", "--count", type=int, default=2000, help="number of questions")
    parser.add_argument("--show", type=int, default=3, help="mistakes to print of each")
    parser.add_argument("--cpu", action="store_true", help="do not use the GPU")
    args = parser.parse_args()
    entities = companion(args.input, "entites.txt")
    for path in filter(None, (args.input, entities, args.training, args.config, args.plain, args.masked)):
        if not path.exists():
            parser.error(f"{path} does not exist; see the top of evaluate.py")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    conditions = Conditions(load_config(args.config))
    with open(args.training, encoding="utf-8") as f:
        trained = {line.strip().rstrip(";") for line in f}
    questions, known = [], 0
    with open(args.input, newline="", encoding="utf-8") as texts, open(entities, encoding="utf-8") as spans:
        rows = csv.reader(texts)
        next(rows)
        for row, line in zip(rows, spans):
            if row[0].rstrip(";") in trained:
                known += 1
                continue
            questions += [(text, row[0], found) for text, found in zip(row[1:], json.loads(line))]
    if not questions:
        raise SystemExit("All of these queries were trained on; use another --seed")
    questions = random.Random(0).sample(questions, min(args.count, len(questions)))
    texts, wanted = [q[0] for q in questions], [same_form(q[1], conditions) for q in questions]
    print(f"{len(questions)} questions; left out {known} queries that were trained on")

    if args.plain:
        model, tokenizer, _ = load(args.plain, device)
        if knows_handles(tokenizer):
            parser.error(f"{args.plain} was trained on masked.csv; use --masked")
        model.eval()
        got = answers(model, tokenizer, texts, device)
        right = [same_form(g, conditions) == w for g, w in zip(got, wanted)]
        report("Plain model", right, list(zip(texts, wanted, got)), args.show)

    if args.tagger.exists():
        found = Reader(args.tagger, device).mask(texts)
    elif args.masked or not args.plain:
        parser.error(f"{args.tagger} does not exist; train it with tagger.py")
    else:
        return
    ideal = []
    for text, _, spans in questions:
        hidden, at = "", 0
        for start, end, handle, *_ in spans:
            hidden, at = hidden + text[at:start] + "${" + handle + "}", end
        ideal.append((hidden + text[at:], {handle: value for _, _, handle, _, value in spans}))
    right = [f[:2] == want for f, want in zip(found, ideal)]
    report("Tagger and names (every value found and looked up)", right,
           [(t, f"wanted {want[0]}", f"found  {f[0]}", str({h: v for h, v in f[1].items() if want[1].get(h) != v})) for t, f, want in zip(texts, found, ideal)], args.show)
    if args.masked:
        model, tokenizer, _ = load(args.masked, device)
        if not knows_handles(tokenizer):
            parser.error(f"{args.masked} was not trained on masked.csv; use --plain")
        model.eval()
        for title, cases in (("Masked model, if all values were found", ideal), ("Tagger and masked model together", found)):
            got = [fill(sql, case[1])[0] for sql, case in zip(answers(model, tokenizer, [c[0] for c in cases], device), cases)]
            report(title, [same_form(g, conditions) == w for g, w in zip(got, wanted)], list(zip([c[0] for c in cases], wanted, got)), args.show)


if __name__ == "__main__":
    main()
