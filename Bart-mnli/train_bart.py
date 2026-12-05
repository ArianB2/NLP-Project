# Fine-tune BART-MNLI as a target finder (player / game / none).
#
# We keep BART's own NLI head and train it on (message, hypothesis) pairs:
#   ("why did u dive mid", "This message is aimed at another player.") -> entailment
#   ("why did u dive mid", "The speaker is complaining about the game.") -> contradiction
#   ("why did u dive mid", "This message is not aimed at anyone.")      -> contradiction
# so the model is used exactly like zero-shot BART afterwards (bart.py).
#
# Training labels are weak: they come from the rules in src/target_heuristics.py
# on the TRAIN split, kept only where the rules are reliable (checked on the
# tuning sheet):
#   player  rule says player                               (97% right on tuning)
#   game    rule says game                                 (88%)
#   none    rule says self and CONDA says not toxic         (93%)
#           + some messages with no cue that CONDA calls    (64%, so capped)
#             not toxic
# The tuning sheet picks the best epoch. Gold is never touched here.
#
# Run: python Bart-mnli/train_bart.py      (about 30-40 min on an M-series Mac)
# Saves the model to models/bart_targets/ and the weak labels to
# data/processed/bart_weak_labels.csv

import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bart import BartTargets, HYPOTHESES, predict  # noqa: E402
from common import MODELS_DIR, ROOT as _ROOT, load_processed  # noqa: E402
from eval_targets import load_targets, merge_self  # noqa: E402
from target_heuristics import guess_target  # noqa: E402

SEED = 13
N_PLAYER = 2500
N_NONE = 2500          # self-talk first, then no-cue messages to fill up
GAME_REPEAT = 4        # game is rare (215 messages), show each one 4 times
EPOCHS = 3
BATCH = 16
LR = 1e-5
HYP = "trained"        # one phrasing per target, see bart.py
SAVE_DIR = MODELS_DIR / "bart_targets"
WEAK_CSV = ROOT / "data" / "processed" / "bart_weak_labels.csv"


def weak_labels():
    df = load_processed()
    tr = df[(df["split"] == "train") & df["label"].notna()].copy()
    tr["lower"] = tr["text"].str.lower().str.strip()
    tr = tr[tr["lower"] != ""].drop_duplicates("lower")
    # drop any text that also shows up in the tuning sheet or gold
    held_out = pd.concat([load_targets("tuning"), load_targets("gold")])["message"]
    tr = tr[~tr["lower"].isin(set(held_out.str.lower().str.strip()))]
    tr["rule"] = tr["text"].apply(guess_target)

    player = tr[tr["rule"] == "player"].sample(N_PLAYER, random_state=SEED)
    game = tr[tr["rule"] == "game"]
    self_talk = tr[(tr["rule"] == "self") & (tr["label"] == 0)]
    no_cue = tr[(tr["rule"] == "none") & (tr["label"] == 0)]
    no_cue = no_cue.sample(max(0, N_NONE - len(self_talk)), random_state=SEED)
    out = pd.concat([player.assign(target="player"), game.assign(target="game"),
                     self_talk.assign(target="none"), no_cue.assign(target="none")])
    return out[["id", "text", "rule", "label", "target"]].reset_index(drop=True)


def make_pairs(weak, hyps):
    pairs = []
    for text, target in zip(weak["text"], weak["target"]):
        repeat = GAME_REPEAT if target == "game" else 1
        for _ in range(repeat):
            for t, phrasings in hyps.items():
                pairs.append((text, phrasings[0], t == target))
    return pairs


def tuning_accuracy(bart, tuning):
    probs = bart.target_probs(tuning["message"].tolist(), HYP)
    return float((predict(probs).values == tuning["target"].values).mean())


if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    weak = weak_labels()
    weak.to_csv(WEAK_CSV, index=False)
    print(f"weak labels -> {WEAK_CSV.relative_to(_ROOT)}")
    print(weak["target"].value_counts().to_string())

    tuning = load_targets("tuning")
    tuning["target"] = tuning["target"].map(merge_self)

    bart = BartTargets()
    print(f"\nbefore training: tuning accuracy {tuning_accuracy(bart, tuning):.3f}")

    pairs = make_pairs(weak, HYPOTHESES[HYP])
    model, tok = bart.model, bart.tok
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(pairs) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / (0.06 * steps)) * max(0.0, (steps - s) / steps))
    print(f"{len(pairs)} pairs per epoch, {EPOCHS} epochs, {steps} steps")

    best = -1.0
    step = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(pairs)
        started, running = time.perf_counter(), 0.0
        for i in range(0, len(pairs), BATCH):
            batch = pairs[i:i + BATCH]
            enc = tok([p for p, _, _ in batch], [h for _, h, _ in batch], return_tensors="pt",
                      padding=True, truncation="only_first", max_length=128).to(bart.device)
            labels = torch.tensor([bart.entail if y else bart.contra for _, _, y in batch],
                                  device=bart.device)
            loss = model(**enc, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            running += loss.item()
            if step % 100 == 0:
                rate = (time.perf_counter() - started) / (i // BATCH + 1)
                left = rate * (steps - step) / 60
                print(f"epoch {epoch} step {step}/{steps} loss {running / 100:.3f} "
                      f"({rate:.2f}s/step, ~{left:.0f} min left)", flush=True)
                running = 0.0
        model.eval()
        acc = tuning_accuracy(bart, tuning)
        print(f"== epoch {epoch}: tuning accuracy {acc:.3f}", flush=True)
        if acc > best:
            best = acc
            model.save_pretrained(SAVE_DIR)
            tok.save_pretrained(SAVE_DIR)
            print(f"   saved to {SAVE_DIR.relative_to(_ROOT)}", flush=True)
    print(f"\nbest tuning accuracy {best:.3f}")
