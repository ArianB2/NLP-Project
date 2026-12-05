# BART-MNLI target finder: who is a message aimed at - player, game or none?
# (self is folded into none: talking to yourself hurts no one.)
#
# BART-MNLI was trained to say whether a sentence (the premise) supports
# another sentence (the hypothesis). We give it the chat message as the
# premise and one hypothesis per target, e.g. "This message is aimed at
# another player." The target whose hypothesis is most strongly supported
# wins. Each target can have a few phrasings; the best one counts.
#
# Hypothesis sets (chosen on the tuning sheet, never on gold):
#   original  your first 6 labels from November, mapped to the 3 targets
#   v2        written for our 3 targets
#   trained   one phrasing per target, the ones train_bart.py fine-tunes on
#
#   python Bart-mnli/bart.py                    zero-shot, every set, tuning sheet
#   python Bart-mnli/bart.py --trained          the fine-tuned model (train_bart.py)
#   add --gold to score on gold instead (once, at the end)
#   python Bart-mnli/bart.py --demo             the 11 example messages from November
#
# Scores are saved to results/bart_targets/<set>_<sheet>.csv (p_player,
# p_game, p_none per message) so the combine step can use them later.

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import MODELS_DIR, RESULTS_DIR  # noqa: E402
from eval_targets import MERGED, load_targets, merge_self, report  # noqa: E402

MODEL = "facebook/bart-large-mnli"
TRAINED_DIR = MODELS_DIR / "bart_targets"
OUT_DIR = RESULTS_DIR / "bart_targets"

HYPOTHESES = {
    # the November labels, template "The criticism is directed at {}."
    "original": {
        "player": ["The criticism is directed at another player.",
                   "The criticism is directed at the entire team."],
        "game": ["The criticism is directed at the video game or its environment.",
                 "The criticism is directed at a technical problem."],
        "none": ["The criticism is directed at the speaker themselves.",
                 "The criticism is directed at nobody in particular."],
    },
    "v2": {
        "player": ["This message is aimed at another player.",
                   "The speaker is insulting or taunting another player.",
                   "The speaker is talking to a teammate or an enemy."],
        "game": ["The speaker is complaining about the game.",
                 "The speaker is complaining about lag, the servers or the map."],
        "none": ["The speaker is talking about themselves.",
                 "This message is not aimed at anyone.",
                 "The speaker is just reacting or chatting."],
    },
    "trained": {
        "player": ["This message is aimed at another player."],
        "game": ["The speaker is complaining about the game."],
        "none": ["This message is not aimed at anyone."],
    },
}

DEMO = ["I can't believe how bad I played today.", "This game is terrible.",
        "That player is so annoying.", "Our team is a mess.", "I'm not mad at anyone.",
        "I'm such an idiot.", "stupid tree", "my shit is lagging", "Great game guys",
        "Player 2 is absolutely dog shit", "Can't believe I missed that shot"]


class BartTargets:
    def __init__(self, model=MODEL, device=None):
        model = str(model)
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else (
                "cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(device).eval()
        label2id = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.entail = label2id["entailment"]
        self.contra = label2id["contradiction"]

    @torch.no_grad()
    def entailment(self, premises, hypotheses, batch_size=32):
        # log P(entailment) vs contradiction for each (premise, hypothesis) pair,
        # the same score Hugging Face's zero-shot pipeline uses
        out = []
        for i in range(0, len(premises), batch_size):
            enc = self.tok(premises[i:i + batch_size], hypotheses[i:i + batch_size],
                           return_tensors="pt", padding=True, truncation="only_first",
                           max_length=128).to(self.device)
            logits = self.model(**enc).logits[:, [self.contra, self.entail]]
            out.append(logits.log_softmax(-1)[:, 1].float().cpu())
        return torch.cat(out)

    def target_probs(self, texts, hyp_set="v2"):
        # one row per text: p_player, p_game, p_none (sum to 1)
        hyps = HYPOTHESES[hyp_set]
        flat = [(t, target, h) for t in range(len(texts))
                for target, phrasings in hyps.items() for h in phrasings]
        scores = self.entailment([texts[t] or "." for t, _, _ in flat], [h for _, _, h in flat])
        df = pd.DataFrame({"text": [t for t, _, _ in flat], "target": [g for _, g, _ in flat],
                           "score": scores.numpy()})
        # best phrasing per target, then softmax across the targets
        best = df.groupby(["text", "target"])["score"].max().unstack()[list(hyps)]
        probs = torch.tensor(best.values).softmax(-1).numpy()
        return pd.DataFrame(probs, columns=[f"p_{t}" for t in hyps])


def predict(probs):
    return probs.idxmax(axis=1).str.replace("p_", "", regex=False)


def run_sheet(bart, sheet, hyp_set, tag=""):
    df = load_targets(sheet)
    df["target"] = df["target"].map(merge_self)
    started = time.perf_counter()
    probs = bart.target_probs(df["message"].tolist(), hyp_set)
    secs = time.perf_counter() - started
    df = pd.concat([df, probs], axis=1)
    df["bart"] = predict(probs)
    kind = "fine-tuned" if tag else "zero-shot"
    print(f"\n== BART {kind}, hypotheses '{hyp_set}', {sheet} set "
          f"({secs / len(df) * 1000:.0f} ms per message on {bart.device}) ==")
    acc = report(df, "bart", MERGED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{tag}{hyp_set}_{sheet}.csv"
    df[["id", "message", "target", "bart", "p_player", "p_game", "p_none"]].to_csv(out, index=False)
    print(f"saved {out.relative_to(ROOT)}")
    return acc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", action="store_true", help="score on gold (once, at the end)")
    ap.add_argument("--hyp", choices=list(HYPOTHESES), help="one hypothesis set (default: all)")
    ap.add_argument("--demo", action="store_true", help="print the November example messages")
    ap.add_argument("--trained", action="store_true", help="use the fine-tuned model")
    args = ap.parse_args()

    bart = BartTargets(TRAINED_DIR) if args.trained else BartTargets()
    tag = "finetuned_" if args.trained else ""
    if args.trained and not args.hyp:
        args.hyp = "trained"
    if args.demo:
        probs = bart.target_probs(DEMO, args.hyp or "v2")
        probs.insert(0, "message", DEMO)
        probs["target"] = predict(probs.drop(columns="message"))
        print(probs.round(2).to_string(index=False))
        sys.exit()

    sheet = "gold" if args.gold else "tuning"
    sets = [args.hyp] if args.hyp else list(HYPOTHESES)
    results = {h: run_sheet(bart, sheet, h, tag) for h in sets}
    print("\naccuracy by hypothesis set:", {h: round(a, 3) for h, a in results.items()})
