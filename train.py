#!/usr/bin/env python3
"""Train the model to turn natural language into SQL.

Reads natural_languages.csv (query + several phrasings per row); every phrasing
is one training example. One epoch is one pass over all of them.

- 1% of the queries are held out with all their phrasings, for validation.
- The loss covers the SQL only, not the question.
- Muon trains the weight matrices inside the blocks, AdamW the
  embedding, norms, head gates and skip weights.
- WHERE conditions are put in table column order, which generate.py already does.
  The phrasings list them in random order, so another order could not be learned.

Usage:
    python3 train.py                  # 2 epochs -> checkpoints/model.pt
    python3 train.py --resume         # continue an interrupted run
    python3 train.py -i masked.csv -o masked_checkpoints     # handles instead of values
    python3 train.py --no-skips --no-head-gates -o plain_checkpoints      # to compare with the plain model
    python3 train.py -i sales_natural_languages.csv -o sales_checkpoints

The model is saved every 500 steps, each time replacing the last one, so cli.py
can already be used while training goes on.
"""
import argparse
import csv
import math
import os
import re
import time
import zlib
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import numpy as np
import torch
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

from generate import Conditions, companion, load_config
from model import Model, ModelConfig
from muon import Muon

HERE = Path(__file__).resolve().parent
PAD, NL, SQL, END = "<|pad|>", "<|nl|>", "<|sql|>", "<|end|>"
LOWER = "<lower>"  # in the vocabulary when questions have to be lower-cased first
PHRASE_SAMPLE = 25000  # texts a phrase tokenizer learns from
SPECIAL = [PAD, NL, SQL, END]  # ids 0-3
END_ID = SPECIAL.index(END)
VALIDATION_SHARE = 0.01
SETTINGS = ("seed", "epochs", "batch_tokens", "lr", "warmup", "weight_decay", "optimizer", "muon_lr")
LENGTH_STEP = 32  # batches are padded to a multiple of this


# ---- data ----

HANDLE = re.compile(r"\$\{[a-z_][a-z0-9_]*_\d+[.}]")  # ${ticker_1} or the start of ${period_1.start}


def is_masked(path):
    with open(path, newline="", encoding="utf-8") as f:
        return next(csv.reader(f))[0] == "masked_query"


def read_rows(path, conditions):
    masked = is_masked(path)  # these are in the right order already
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            yield row[0] if masked else conditions.canonical(row[0]), row[1:]


def train_tokenizer(path, conditions, vocab_size):
    """Byte-level BPE. Digits stay separate, so numbers are copied digit by digit. A handle is a single token.

    With masked data nothing has to be copied letter by letter, so questions are lower-cased and a token may run across
    several words ("group by"). That halves the number of tokens. LOWER in the vocabulary marks such a tokenizer.
    """
    masked, handles = is_masked(path), set()

    def pieces(i, texts):
        """What to learn from: everything, or the text between the handles of every few queries (whole texts are slow)."""
        if not masked:
            return texts if i % 5 == 0 else []
        for text in texts:
            handles.update(HANDLE.findall(text))
        return [piece for text in [texts[0]] + [t.lower() for t in texts[1:]] for piece in HANDLE.split(text) if piece] if i % every == 0 else []

    every = 1
    if masked:
        with open(path, encoding="utf-8") as file:
            every = max(1, sum(1 for _ in file) // PHRASE_SAMPLE)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=not masked)])
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL + [LOWER] * masked, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    texts = (piece for i, (sql, phrasings) in enumerate(read_rows(path, conditions)) for piece in pieces(i, [sql] + phrasings))
    tokenizer.train_from_iterator(texts, trainer)
    if handles:
        kinds = {}
        for handle in handles:
            kind, number = re.fullmatch(r"\$\{(\w+)_(\d+)[.}]", handle).groups()
            kinds[kind, handle[-1]] = max(int(number), kinds.get((kind, handle[-1]), 0))
        tokenizer.add_tokens([AddedToken(f"${{{kind}_{i}{end}", normalized=False)
                              for (kind, end), most in sorted(kinds.items()) for i in range(1, most + 1)])
    return tokenizer


def encode_prompt(tokenizer, text):
    if tokenizer.token_to_id(LOWER) is not None:
        text = text.lower()
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return [SPECIAL.index(NL)] + ids + [SPECIAL.index(SQL)]


class Examples:
    """Token ids of all examples in one flat array."""

    def __init__(self):
        self.chunks, self.lengths, self.prompt_lengths, self.skipped = [], [], [], 0

    def add(self, prompt, answer, context):
        if len(prompt) + len(answer) > context + 1:  # the last token is only a target
            self.skipped += 1
            return
        self.chunks.append(np.array(prompt + answer, dtype=np.uint16))
        self.lengths.append(len(prompt) + len(answer))
        self.prompt_lengths.append(len(prompt))

    def finish(self):
        self.tokens = np.concatenate(self.chunks)
        self.chunks = None
        self.lengths, self.prompt_lengths = np.array(self.lengths), np.array(self.prompt_lengths)
        self.starts = np.concatenate(([0], np.cumsum(self.lengths)[:-1]))
        return self

    def __len__(self):
        return len(self.lengths)

    def batches(self, batch_tokens, rng=None):
        """Lists of example indices with similar lengths and at most batch_tokens padded tokens."""
        order = np.arange(len(self)) if rng is None else rng.permutation(len(self))
        result = []
        for i in range(0, len(order), 16384):
            pool = order[i:i + 16384]
            batch = []
            for index in pool[np.argsort(self.lengths[pool], kind="stable")]:
                if batch and padded(self.lengths[index] - 1) * (len(batch) + 1) > batch_tokens:
                    result.append(batch)
                    batch = []
                batch.append(index)
            result.append(batch)
        if rng is not None:
            rng.shuffle(result)
        return result

    def tensors(self, batch, device):
        width = padded(max(self.lengths[i] for i in batch) - 1)
        inputs = np.zeros((len(batch), width), dtype=np.int64)
        targets = np.full((len(batch), width), -1, dtype=np.int64)
        for row, i in enumerate(batch):
            start, length, prompt = self.starts[i], self.lengths[i], self.prompt_lengths[i]
            tokens = self.tokens[start:start + length]
            inputs[row, :length - 1] = tokens[:-1]
            targets[row, prompt - 1:length - 1] = tokens[prompt:]
        return [torch.from_numpy(a).pin_memory().to(device, non_blocking=True) if device.type == "cuda"
                else torch.from_numpy(a) for a in (inputs, targets)]

    def prompt_and_answer(self, i):
        tokens = self.tokens[self.starts[i]:self.starts[i] + self.lengths[i]].tolist()
        return tokens[:self.prompt_lengths[i]], tokens[self.prompt_lengths[i]:-1]


def padded(length):
    return -(-int(length) // LENGTH_STEP) * LENGTH_STEP


def load_examples(path, conditions, tokenizer, context, seed):
    """Return (training examples, validation examples), split by query."""
    train, validation = Examples(), Examples()
    rng, masked = np.random.default_rng(seed), is_masked(path)

    def held_out(sql):
        if not masked:
            return rng.random() < VALIDATION_SHARE
        # each text has a row of its own here: keep all that ask for the same query together
        kind = re.sub(r"_\d+(?=[.}])", "", sql)
        return zlib.crc32(f"{seed} {kind}".encode()) % 10000 < VALIDATION_SHARE * 10000

    def encode(rows):
        change = str.lower if tokenizer.token_to_id(LOWER) is not None else str
        texts = [text for sql, phrasings in rows for text in [sql] + [change(p) for p in phrasings]]
        ids = iter(tokenizer.encode_batch(texts, add_special_tokens=False))
        for sql, phrasings in rows:
            answer = next(ids).ids + [END_ID]
            split = validation if held_out(sql) else train
            for _ in phrasings:
                split.add([SPECIAL.index(NL)] + next(ids).ids + [SPECIAL.index(SQL)], answer, context)

    rows = []
    for row in read_rows(path, conditions):  # in pieces, to keep memory low
        rows.append(row)
        if len(rows) == 5000:
            encode(rows)
            rows = []
    if rows:
        encode(rows)
    return train.finish(), validation.finish()


# ---- evaluation ----

@torch.no_grad()
def validation_loss(model, examples, args, device):
    model.eval()
    total = count = 0
    for batch in examples.batches(args.batch_tokens):
        inputs, targets = examples.tensors(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss = model(inputs, targets)
        n = (targets >= 0).sum().item()
        total, count = total + loss.item() * n, count + n
    model.train()
    return total / count


def exact_match(model, examples, tokenizer, device, limit):
    """Share of held-out examples whose generated SQL equals the reference exactly."""
    model.eval()
    chosen = np.random.default_rng(0).permutation(len(examples))[:limit]
    chosen = chosen[np.argsort(examples.prompt_lengths[chosen])]
    correct, wrong = 0, []
    for i in range(0, len(chosen), 128):
        pairs = [examples.prompt_and_answer(j) for j in chosen[i:i + 128]]
        with torch.autocast(device.type, dtype=torch.bfloat16):
            answers = model.generate([p for p, _ in pairs], END_ID)
        for (prompt, reference), answer in zip(pairs, answers):
            if answer == reference:
                correct += 1
            else:
                wrong.append((prompt[1:-1], reference, answer))
    model.train()
    return correct / len(chosen), [[tokenizer.decode(ids) for ids in item] for item in wrong]


# ---- training ----

def learning_rate_factor(step, total, warmup):
    """Linear warm-up to 1, then cosine decay to a tenth."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, progress)))


def make_optimizers(model, args, device):
    """Return [(optimizer, peak learning rate)]."""
    matrices, vectors, hidden, result = [], [], [], []
    for name, p in model.named_parameters():
        if p.dim() < 2 or "head_gate" in name or name == "skip_weights":
            vectors.append(p)
        elif args.optimizer == "muon" and name.startswith("blocks."):
            hidden.append(p)
        else:
            matrices.append(p)  # with Muon only the embedding, which is also the output layer
    if args.optimizer == "muon":
        result.append((Muon(hidden, lr=args.muon_lr), args.muon_lr))
    groups = [{"params": matrices, "weight_decay": args.weight_decay}, {"params": vectors, "weight_decay": 0.0}]
    result.append((torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda"), args.lr))
    return result


def save(path, model, tokenizer, **extra):
    """Write to a temporary file first, so an interruption cannot damage a checkpoint."""
    partial = path.with_name(path.name + ".partial")
    torch.save({"config": asdict(model.config), "model": model.state_dict(),
                "tokenizer": tokenizer.to_str(), **extra}, partial)
    os.replace(partial, path)


def load(path, device):
    """Return (model, tokenizer, whole checkpoint)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Model(ModelConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, Tokenizer.from_str(checkpoint["tokenizer"]), checkpoint


def main():
    parser = argparse.ArgumentParser(description="Train natural language -> SQL.")
    parser.add_argument("-i", "--input", type=Path, default=HERE / "natural_languages.csv")
    parser.add_argument("--config", type=Path, help="settings of generate.py (default: named after the input)")
    parser.add_argument("-o", "--output", type=Path, default=HERE / "checkpoints", help="folder for checkpoints")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-tokens", type=int, default=16384, help="padded tokens per batch; lower it if out of memory")
    parser.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    parser.add_argument("--muon-lr", type=float, default=0.01, help="peak learning rate of Muon")
    parser.add_argument("--lr", type=float, default=1e-3, help="peak learning rate of AdamW")
    parser.add_argument("--warmup", type=int, default=300, help="steps")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--vocab", type=int, default=4096, help="maximum vocabulary size")
    parser.add_argument("--no-skips", dest="skips", action="store_false", help="leave out the U-net skips")
    parser.add_argument("--no-head-gates", dest="head_gates", action="store_false", help="leave out the gates of the attention heads")
    parser.add_argument("--eval-every", type=int, default=1000, help="steps between validations")
    parser.add_argument("--save-every", type=int, default=500, help="steps between saves, each replacing the last")
    parser.add_argument("--log-every", type=int, default=100, help="steps between progress lines")
    parser.add_argument("--max-steps", type=int, help="stop early, for a quick trial")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="continue from the last saved state")
    parser.add_argument("--overwrite", action="store_true", help="start over although a checkpoint exists")
    args = parser.parse_args()

    final_path, state_path = args.output / "model.pt", args.output / "training_state.pt"
    if args.resume and not state_path.exists():
        parser.error(f"nothing to resume: {state_path} does not exist")
    if not args.resume and not args.overwrite and (final_path.exists() or state_path.exists()):
        parser.error(f"{args.output} already holds a checkpoint; use --resume, --overwrite or another -o")
    config_path = args.config or companion(args.input, "config.json")
    if not config_path.exists():
        parser.error(f"{config_path} does not exist; name the settings the data was generated with using --config")
    conditions = Conditions(load_config(config_path))
    args.output.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("Warning: no GPU found, training will be very slow")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    started = time.perf_counter()
    state = None
    if args.resume:
        model, tokenizer, state = load(state_path, device)
        # The schedule must stay the same. Runs from before Muon was added used AdamW.
        for name, value in {"optimizer": "adamw", **state["settings"]}.items():
            setattr(args, name, value)
    else:
        tokenizer = train_tokenizer(args.input, conditions, args.vocab)
        model = Model(ModelConfig(vocab_size=tokenizer.get_vocab_size(), skips=args.skips, head_gates=args.head_gates)).to(device)
    train, validation = load_examples(args.input, conditions, tokenizer, model.config.context, args.seed)
    print(f"{len(train)} training and {len(validation)} validation examples, vocabulary {tokenizer.get_vocab_size()}, "
          f"longest {max(train.lengths.max(), validation.lengths.max())} tokens, "
          f"{train.skipped + validation.skipped} too long and skipped ({time.perf_counter() - started:.0f}s)", flush=True)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {device}", flush=True)

    optimizers = make_optimizers(model, args, device)
    done = 0
    if state:
        saved = state["optimizer"] if isinstance(state["optimizer"], list) else [state["optimizer"]]
        for (optimizer, _), values in zip(optimizers, saved):
            optimizer.load_state_dict(values)
        done = state["step"]
        print(f"Resuming after step {done} with {args.optimizer}")
        state = None

    epochs = [train.batches(args.batch_tokens, np.random.default_rng([args.seed, e])) for e in range(args.epochs)]
    total = sum(map(len, epochs))
    settings = {k: getattr(args, k) for k in SETTINGS}

    def checkpoint(step):
        save(final_path, model, tokenizer, step=step)  # for cli.py
        save(state_path, model, tokenizer, optimizer=[o.state_dict() for o, _ in optimizers], step=step, settings=settings)

    step, running, tokens, clock = 0, [], 0, time.perf_counter()
    for epoch, batches in enumerate(epochs, 1):
        for batch in batches:
            step += 1
            if step <= done:
                continue
            factor = learning_rate_factor(step - 1, total, args.warmup)
            for optimizer, peak in optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = peak * factor
            inputs, targets = train.tensors(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = model(inputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for optimizer, _ in optimizers:
                optimizer.step()
            model.zero_grad(set_to_none=True)
            running.append(loss.detach())
            tokens += inputs.numel()
            if step % args.log_every == 0:
                mean = torch.stack(running).mean().item()  # also waits for the GPU
                if not math.isfinite(mean):
                    raise SystemExit(f"Loss is {mean} at step {step}; stopping. Start again with a lower --lr or --muon-lr")
                speed = tokens / (time.perf_counter() - clock)
                left = (total - step) * (time.perf_counter() - clock) / len(running) / 60
                print(f"epoch {epoch} step {step}/{total} loss {mean:.4f} "
                      f"{speed / 1000:.0f}k tokens/s, about {left:.0f} min left", flush=True)
                running, tokens, clock = [], 0, time.perf_counter()
            if step % args.eval_every == 0:
                print(f"  validation loss {validation_loss(model, validation, args, device):.4f}", flush=True)
                clock, running, tokens = time.perf_counter(), [], 0
            if step % args.save_every == 0:
                pause = time.perf_counter()
                checkpoint(step)
                clock += time.perf_counter() - pause  # keep saving out of the speed estimate
            if step == args.max_steps:
                break
        if step <= done:
            continue
        share, _ = exact_match(model, validation, tokenizer, device, 1000)
        print(f"end of epoch {epoch}: validation loss {validation_loss(model, validation, args, device):.4f}, "
              f"exact SQL match {share:.1%} on {min(1000, len(validation))} held-out examples", flush=True)
        checkpoint(step)
        clock, running, tokens = time.perf_counter(), [], 0
        if step == args.max_steps:
            break
    print(f"Saved {final_path} ({(time.perf_counter() - started) / 60:.1f} min in total)")


if __name__ == "__main__":
    main()
