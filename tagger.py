#!/usr/bin/env python3
"""Train the tagger, which finds the values in a question: names, numbers, dates.

    apple trades above 10k   ->   ${company_name_1} trades above ${number_1}

It labels every token as the beginning (B), the inside (I) or no part (O) of a value.
What it finds is looked up by resolver.py, and the SQL is written by the model that
was trained on masked.csv.

- Reads natural_languages.csv and entites.txt, one epoch.
- It reads in both directions: in "HSBC as the broker" the hint comes after the name.
- Its vocabulary is made from texts without their values, so that a new name is cut
  into pieces just like a known one.
- Some names are replaced by made-up ones, so that it learns where names stand and
  not only which ones there are.
- A tenth of the names is never shown in training, to measure how it does on new ones.

Usage:
    python3 tagger.py                 # -> tagger_checkpoints/tagger.pt
    python3 tagger.py --ask           # type questions and see what it finds
    python3 tagger.py --update-names  # after the table got new names; no training
"""
import argparse
import csv
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from generate import HANDLE, MAIN_TABLE, OWN_TYPES, companion, name_handles, prepare, unmask
from model import Model, ModelConfig
from resolver import Names, resolve
from train import learning_rate_factor, make_optimizers, padded

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "tagger_checkpoints" / "tagger.pt"
MANY = 20  # names are only made up or held out for columns with at least so many
WORD = re.compile(r"\w+")


class Tagger(Model):
    """The same transformer as for the SQL, but looking both ways and with a label per token."""

    def __init__(self, config, labels):
        super().__init__(config)
        self.head = nn.Linear(config.dim, labels)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens, visible, targets=None):
        x = self.hidden_states(tokens, mask=visible[:, None, None, :])
        if targets is None:
            return self.head(x)
        return F.cross_entropy(self.head(x[visible]).float(), targets[visible])


# ---- data ----

def read_examples(texts_path, entities_path):
    """[(text, [[start, end, handle, column, value], ...]), ...] for each query."""
    with open(texts_path, newline="", encoding="utf-8") as texts, open(entities_path, encoding="utf-8") as entities:
        rows = csv.reader(texts)
        next(rows)
        for number, line in enumerate(entities, 1):
            spans, row = json.loads(line), next(rows, None)
            if not isinstance(spans, list) or row is None or len(spans) != len(row) - 1:
                raise SystemExit(f"{entities_path} line {number} does not fit {texts_path}; run generate.py again")
            yield list(zip(row[1:], spans))


def kind(handle):
    return handle.rsplit("_", 1)[0]


def train_tokenizer(examples, vocab_size):
    def without_values():
        for text, spans in examples:
            at = 0
            for start, end, *_ in spans:
                yield text[at:start]
                at = end
            yield text[at:]

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Whitespace(), pre_tokenizers.Punctuation(), pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False)])
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<|pad|>"], show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(without_values(), trainer)
    return tokenizer


def made_up(name, usual, rng):
    """A name of the same shape: Goldman Sachs -> Bultrin Vochs. Words of several names, such as Inc, stay."""
    def letter(match):
        old = match[0]
        new = rng.choice("aeiou" if old.lower() in "aeiou" else "bcdfghjklmnpqrstvwxyz")
        return new.upper() if old.isupper() else new

    def word(match):
        return match[0] if match[0].lower() in usual else re.sub(r"[A-Za-z]", letter, re.sub(r"\d", lambda _: str(rng.randrange(10)), match[0]))
    return WORD.sub(word, name)


def replace_names(text, spans, many, usual, rng):
    """The text with about half of its names made up, and the moved spans."""
    result, new, at = "", [], 0
    for start, end, handle, *rest in spans:
        name = text[start:end]
        if kind(handle) in many and rng.random() < 0.5:
            name = made_up(name, usual, rng)
        result += text[at:start]
        new.append([len(result), len(result) + len(name), handle, *rest])
        result += name
        at = end
    return result + text[at:], new


class Examples:
    def __init__(self):
        self.tokens, self.tags, self.lengths, self.skipped = [], [], [], 0

    def add(self, tokens, tags, context):
        if not 0 < len(tokens) <= context:
            self.skipped += 1
            return
        self.tokens.append(np.array(tokens, dtype=np.uint16))
        self.tags.append(np.array(tags, dtype=np.uint8))
        self.lengths.append(len(tokens))

    def finish(self):
        self.tokens, self.tags = (np.concatenate(x) if x else np.zeros(0, dtype=np.uint8) for x in (self.tokens, self.tags))
        self.lengths = np.array(self.lengths, dtype=np.int64)
        self.starts = np.cumsum(self.lengths) - self.lengths
        return self

    def __len__(self):
        return len(self.lengths)

    def batches(self, batch_tokens, rng=None):
        """Lists of examples with similar lengths."""
        order = np.arange(len(self)) if rng is None else rng.permutation(len(self))
        result = []
        for i in range(0, len(order), 16384):
            pool, batch = order[i:i + 16384], []
            for index in pool[np.argsort(self.lengths[pool], kind="stable")]:
                if batch and padded(self.lengths[index]) * (len(batch) + 1) > batch_tokens:
                    result.append(batch)
                    batch = []
                batch.append(index)
            result.append(batch)
        if rng is not None:
            rng.shuffle(result)
        return result

    def tensors(self, batch, device):
        width = padded(max(self.lengths[i] for i in batch))
        tokens, tags = np.zeros((2, len(batch), width), dtype=np.int64)
        for row, i in enumerate(batch):
            start, length = self.starts[i], self.lengths[i]
            tokens[row, :length], tags[row, :length] = self.tokens[start:start + length], self.tags[start:start + length]
        visible = np.arange(width) < self.lengths[batch][:, None]
        return [torch.from_numpy(a).to(device) for a in (tokens, visible, tags)]


def tag_tokens(offsets, spans, index):
    """The label of every token: 0 outside, 1 + 2 * kind at the beginning, 2 + 2 * kind inside of a value."""
    tags, at = [0] * len(offsets), 0
    for start, end, handle, *_ in spans:
        first = True
        while at < len(offsets) and offsets[at][0] < end:
            if offsets[at][0] >= start:
                tags[at] = 1 + 2 * index[kind(handle)] + (not first)
                first = False
            at += 1
    return tags


def prepare_data(args):
    """Return (tokenizer, kinds, training examples, [held-out texts], [texts with names never seen in training])."""
    rng, entities = random.Random(args.seed), companion(args.input, "entites.txt")
    names, kinds = defaultdict(set), set()
    for example in read_examples(args.input, entities):
        for _, spans in example:
            for _, _, handle, _, value in spans:
                kinds.add(kind(handle))
                if kind(handle) not in OWN_TYPES:
                    names[kind(handle)].add(value)
    many = {k for k, values in names.items() if len(values) >= MANY}
    hidden = {v for k in sorted(many) for v in rng.sample(sorted(names[k]), int(len(names[k]) * args.hide_names))}
    counts = defaultdict(int)
    for k in many:
        for value in names[k]:
            for word in set(WORD.findall(value.lower())):
                counts[word] += 1
    usual, kinds = {w for w, n in counts.items() if n >= 3 and not w.isdigit()}, sorted(kinds)
    index = {k: i for i, k in enumerate(kinds)}

    tokenizer = train_tokenizer((x for i, example in enumerate(read_examples(args.input, entities)) if i % 5 == 0 for x in example), args.vocab)
    train, held_out, unseen = Examples(), [], []

    def encode(examples):
        for (_, spans), encoding in zip(examples, tokenizer.encode_batch([text for text, _ in examples])):
            train.add(encoding.ids, tag_tokens(encoding.offsets, spans, index), args.context)

    waiting = []
    for example in read_examples(args.input, entities):
        held = rng.random() < 0.01
        for text, spans in example:
            if any(kind(h) in many and v in hidden for _, _, h, _, v in spans):
                if len(unseen) < 20000:
                    unseen.append((text, spans))
            elif held:
                held_out.append((text, spans))
            else:
                waiting.append(replace_names(text, spans, many, usual, rng) if rng.random() < args.made_up else (text, spans))
        if len(waiting) >= 20000:
            encode(waiting)
            waiting = []
    if waiting:
        encode(waiting)
    rng.shuffle(unseen)
    rng.shuffle(held_out)
    return tokenizer, kinds, train.finish(), held_out[:2000], unseen[:2000]


# ---- use ----

def best_path(scores):
    """The labels with the highest total score in which every I follows a B or I of its kind."""
    steps, labels = scores.shape
    inside = np.arange(2, labels, 2)
    total, back = scores[0].copy(), np.zeros((steps, labels), dtype=np.int64)
    total[inside] = -np.inf
    for t in range(1, steps):
        best = int(total.argmax())
        new = scores[t] + total[best]
        back[t] = best
        from_begin = total[inside - 1] >= total[inside]
        back[t, inside] = np.where(from_begin, inside - 1, inside)
        new[inside] = scores[t, inside] + np.maximum(total[inside - 1], total[inside])
        total = new
    path = [int(total.argmax())]
    for t in range(steps - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return path[::-1]


def read_tags(text, offsets, tags, kinds, scores):
    """[(start, end, kind, all kinds with the most likely first)], always whole words."""
    result = []
    for (start, end), tag, row in zip(offsets, tags, scores):
        if tag and tag % 2:
            result.append([start, end, kinds[(tag - 1) // 2], [kinds[i] for i in np.argsort(-row[1::2])]])
        elif tag:
            result[-1][1] = end
    for span in result:
        while span[0] > 0 and re.match(r"\w\w", text[span[0] - 1:span[0] + 1]):
            span[0] -= 1
        while re.match(r"\w\w", text[span[1] - 1:span[1] + 1]):
            span[1] += 1
    return [tuple(s) for i, s in enumerate(result) if i == 0 or s[0] >= result[i - 1][1]]


class Reader:
    """A trained tagger with the names of its table."""

    def __init__(self, path, device):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.kinds, self.device, self.day_first = checkpoint["kinds"], device, checkpoint["day_first"]
        self.names = Names(checkpoint["names"])
        self.tokenizer = Tokenizer.from_str(checkpoint["tokenizer"])
        self.model = Tagger(ModelConfig(**checkpoint["config"]), 1 + 2 * len(self.kinds)).to(device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    def find(self, texts):
        return find_values(self.model, self.tokenizer, self.kinds, texts, self.device)

    def improve(self, text, spans):
        """The spans with the help of the list of names: joins a name that was cut in two and adds ones that were overlooked."""
        result = []
        for span in spans:
            before = result[-1] if result else None
            if before and before[2] == span[2] and span[2] in self.names.spellings and not text[before[1]:span[0]].strip() \
                    and self.names.find(span[2], text[before[0]:span[1]])[1] is not None:
                result[-1] = (before[0], span[1], *before[2:])
            else:
                result.append(span)
        at, added = 0, []
        for start, end in [s[:2] for s in result] + [(len(text), len(text))]:
            added += [(at + a, at + b, k, [k]) for a, b, k in self.names.overlooked(text[at:start])]
            at = end
        return sorted(result + added)

    def mask(self, texts):
        """[(masked text, {handle: value}, [(typed text, handle, value or None, how it was found)])]"""
        result = []
        for text, spans in zip(texts, self.find(texts)):
            found, hours, notes = [], [], []
            for start, end, k, ranking in self.improve(text, spans):
                k, value, how = resolve(k, text[start:end], self.names, self.day_first, hours, ranking)
                if k == "hour" and value:
                    hours.append(value)
                found.append((start, end, k, k, value))
                notes.append((text[start:end], value, how))
            handles = name_handles(found)
            hidden, at = "", 0
            for (start, end, *_), handle in zip(found, handles):
                hidden += text[at:start] + "${" + handle + "}"
                at = end
            result.append((hidden + text[at:], {h: f[4] for h, f in zip(handles, found)}, [(n[0], h, *n[1:]) for n, h in zip(notes, handles)]))
        return result


def knows_handles(tokenizer):
    """Whether this tokenizer of an SQL model was made for masked.csv."""
    return any(token.startswith("${") and token[-2:-1].isdigit() for token in tokenizer.get_vocab())


def fill(sql, values):
    """The SQL with its values, and None or what is wrong with it."""
    used = {match[1] for match in HANDLE.finditer(sql)}
    unknown = [handle for handle in used if values.get(handle) is None]
    if unknown:
        return sql, "no value for " + ", ".join(sorted(unknown))
    try:
        return unmask(sql, values), None
    except ValueError as error:  # such as a name where the SQL needs a date
        return sql, str(error)


@torch.inference_mode()
def find_values(model, tokenizer, kinds, texts, device):
    """[(start, end, kind, ranking of the kinds), ...] for each text."""
    encoded, result = tokenizer.encode_batch(list(texts)), [[] for _ in texts]
    order = sorted((i for i in range(len(texts)) if encoded[i].ids), key=lambda i: len(encoded[i].ids))
    for at in range(0, len(order), 64):
        batch = order[at:at + 64]
        width = max(len(encoded[i].ids) for i in batch)
        if width > model.config.context:
            raise ValueError(f"a text of {width} tokens is longer than {model.config.context}")
        tokens = torch.tensor([encoded[i].ids + [0] * (width - len(encoded[i].ids)) for i in batch], device=device)
        lengths = torch.tensor([len(encoded[i].ids) for i in batch], device=device)
        visible = torch.arange(width, device=device) < lengths[:, None]
        scores = model(tokens, visible).float().log_softmax(-1).cpu().numpy()
        for i, s in zip(batch, scores):
            result[i] = read_tags(texts[i], encoded[i].offsets, best_path(s[:len(encoded[i].ids)]), kinds, s)
    return result


def share_right(model, tokenizer, kinds, examples, device):
    """(share of texts with every value right, share of values found, share of found ones that are right, mistakes)"""
    model.eval()
    whole = right = expected = found = 0
    mistakes = []
    for (text, spans), got in zip(examples, find_values(model, tokenizer, kinds, [t for t, _ in examples], device)):
        want = [(start, end, kind(handle)) for start, end, handle, *_ in spans]
        got = [span[:3] for span in got]
        whole, expected, found, right = whole + (want == got), expected + len(want), found + len(got), right + len(set(want) & set(got))
        if want != got:
            mistakes.append((text, [(text[a:b], k) for a, b, k in sorted(set(want) - set(got))], [(text[a:b], k) for a, b, k in sorted(set(got) - set(want))]))
    model.train()
    return whole / len(examples), right / max(1, expected), right / max(1, found), mistakes


# ---- training ----

def table_names(args):
    """The names of the tables for the resolver, and whether the day comes first in dates like 5/3/2024 (first table)."""
    if len(args.csv) != len(args.config):
        raise SystemExit(f"{len(args.csv)} tables but {len(args.config)} configs: give one --config per --csv")
    merged, day_first = {}, None
    for csv_path, config in zip(args.csv, args.config):
        schema, data = prepare(csv_path, config, None, random.Random(0))
        for kind, spellings in Names.from_table(schema, data[1]).spellings.items():  # a column such as country may be in several tables
            for spelling, values in spellings.items():
                known = merged.setdefault(kind, {}).setdefault(spelling, [])
                known += [v for v in values if v not in known]
        day_first = schema.config.get("day_first", True) if day_first is None else day_first
    return merged, day_first


def save(path, content):
    partial = path.with_name(path.name + ".partial")
    torch.save(content, partial)
    os.replace(partial, path)


def show(reader):
    print('Type a question to see its values, or "exit".')
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text.lower() in ("exit", "quit"):
            return
        if text:
            masked, _, notes = reader.mask([text])[0]
            print(masked)
            for typed, handle, value, how in notes:
                print(f"  {handle}: {typed} -> {value} ({how})")


def main():
    parser = argparse.ArgumentParser(description="Train the tagger that finds the values in a question.")
    parser.add_argument("-i", "--input", type=Path, default=HERE / "natural_languages.csv", help="the texts; entites.txt must be next to it")
    parser.add_argument("--csv", type=Path, nargs="+", default=[MAIN_TABLE], help="the tables, for the list of names")
    parser.add_argument("--config", type=Path, nargs="+", help="settings of generate.py, one per table (default: named after the input)")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT, help="where to save the tagger")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, help="stop early, for a quick trial")
    parser.add_argument("--batch-tokens", type=int, default=32768)
    parser.add_argument("--vocab", type=int, default=1024)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--warmup", type=int, default=100, help="steps")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--hide-names", type=float, default=0.1, help="share of the names kept out of training as a test")
    parser.add_argument("--made-up", type=float, default=1.0, help="share of the texts that get made-up names")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing tagger")
    parser.add_argument("--ask", action="store_true", help="try the trained tagger")
    parser.add_argument("--update-names", action="store_true", help="read the names of the table again")
    parser.add_argument("--cpu", action="store_true", help="do not use the GPU")
    args = parser.parse_args()
    args.config = args.config or [companion(args.input, "config.json")]
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if (args.ask or args.update_names) and not args.output.exists():
        parser.error(f"{args.output} does not exist; train it first")
    if args.ask:
        return show(Reader(args.output, torch.device("cpu")))  # small enough
    for path in (args.input, companion(args.input, "entites.txt"), *args.config, *args.csv):
        if not args.update_names and not path.exists():
            parser.error(f"{path} does not exist")
    if args.update_names:
        checkpoint = torch.load(args.output, map_location="cpu", weights_only=True)
        checkpoint["names"], checkpoint["day_first"] = table_names(args)
        save(args.output, checkpoint)
        return print(f"{args.output} knows {sum(map(len, checkpoint['names'].values()))} spellings now")
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} exists; use --overwrite or another -o")

    started = time.perf_counter()
    torch.manual_seed(args.seed)
    names, day_first = table_names(args)
    tokenizer, kinds, train, held_out, unseen = prepare_data(args)
    config = ModelConfig(vocab_size=tokenizer.get_vocab_size(), dim=args.dim, layers=args.layers, context=args.context,
                         heads=args.dim // 32, kv_heads=max(1, args.dim // 64), hidden=padded(args.dim * 8 / 3))
    model = Tagger(config, 1 + 2 * len(kinds)).to(device)
    print(f"{len(train)} training texts, {train.skipped} too long and skipped; kinds: {', '.join(kinds)} ({time.perf_counter() - started:.0f}s)")
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {device}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    optimizers = make_optimizers(model, args, device)
    epochs = [train.batches(args.batch_tokens, np.random.default_rng([args.seed, e])) for e in range(args.epochs)]
    total = sum(map(len, epochs))
    total = min(total, args.max_steps or total)
    running, seen, clock = [], 0, time.perf_counter()
    for step, batch in enumerate((b for batches in epochs for b in batches), 1):
        if step > total:
            break
        for optimizer, peak in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = peak * learning_rate_factor(step - 1, total, args.warmup)
        tokens, visible, tags = train.tensors(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(tokens, visible, tags)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for optimizer, _ in optimizers:
            optimizer.step()
        model.zero_grad(set_to_none=True)
        running.append(loss.detach())
        seen += tokens.numel()
        if step % args.log_every == 0 or step == total:
            mean, spent = torch.stack(running).mean().item(), time.perf_counter() - clock
            if not math.isfinite(mean):
                raise SystemExit(f"Loss is {mean} at step {step}; try a lower --lr or --muon-lr")
            print(f"step {step}/{total} loss {mean:.4f} {seen / spent / 1000:.0f}k tokens/s, "
                  f"about {(total - step) * spent / len(running) / 60:.0f} min left", flush=True)
            running, seen, clock = [], 0, time.perf_counter()
    save(args.output, {"config": asdict(config), "model": {k: v.cpu() for k, v in model.state_dict().items()}, "tokenizer": tokenizer.to_str(),
                       "kinds": kinds, "names": names, "day_first": day_first})
    for label, examples in (("known names", held_out), ("names never seen in training", unseen)):
        if examples:
            whole, found, right, mistakes = share_right(model, tokenizer, kinds, examples, device)
            print(f"{label}: every value right in {whole:.1%} of {len(examples)} new texts; {found:.1%} of the values found, {right:.1%} of the finds right")
            for text, missed, extra in mistakes[:3]:
                print(f"    {text}\n      missed {missed}, found instead {extra}")
    print(f"Saved {args.output} ({(time.perf_counter() - started) / 60:.1f} min in total)")


if __name__ == "__main__":
    main()
