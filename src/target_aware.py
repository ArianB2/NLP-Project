# Step 6: target-aware hostility score (our system).
#
# Starts from the DistilBERT (message) score and moves it using who the
# message is aimed at and what kind of words it has:
#
#   1. target = rules (src/target_heuristics.py) when they find a cue,
#      otherwise the fine-tuned BART target finder (Bart-mnli/bart.py)
#   2. profanity aimed at the game or at nobody, with no insult that can
#      only be about a person          -> score goes down  (weight a)
#   3. aimed at a player: each strong insult -> up (b), each mild taunt -> up (c),
#      profanity -> up (e)
#
#   z = logit(DistilBERT score) - a*[...] + b*strong + c*mild + e*[...]
#   hostile if sigmoid(z) >= threshold
#
# The weights and threshold are picked on the tuning sheet (300 dev rows we
# labeled), never on gold. Ablations switch parts off:
#   target_aware            everything
#   target_aware_target     only step 2 (target)
#   target_aware_insults    only step 3 (insult words)
#   target_aware_lr         same features, logistic regression fitted on the
#                           tuning sheet instead of hand-set weights
#
# Writes results/predictions/<system>.csv for every test message, so
# evaluate.py scores them next to the baselines.
#
# Run: python src/target_aware.py      (~2 min: BART + DistilBERT on ~4,100 messages)
#      then python src/evaluate.py
#
# TargetAwareScorer (bottom of this file) scores one message at a time with the
# learned weights; the demo (app.py) uses it.

import itertools
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from common import (LABELS_DIR, MODELS_DIR, PRED_DIR, RESULTS_DIR, ROOT, has_profanity,
                    hostile_metrics, load_processed)
from target_heuristics import (DESCRIBERS, HOSTILE_WORDS, find_cues, grams, guess_target,
                               has_person_insult, insult_counts, me_as_object)
from train_distilbert import load_model, predict_scores

sys.path.insert(0, str(ROOT / "Bart-mnli"))
from bart import TRAINED_DIR, BartTargets  # noqa: E402

FEATURES_CSV = RESULTS_DIR / "target_aware_features.csv"
PARAMS_JSON = RESULTS_DIR / "target_aware_params.json"
GRID = {
    "a": [0, 1, 2, 3, 4, 6],        # profanity not aimed at a player: down
    "b": [0, 0.5, 1, 2, 3],         # per strong insult at a player: up
    "c": [0, 0.5, 1, 2],            # per mild taunt at a player: up
    "e": [0, 0.5, 1, 2],            # profanity at a player: up
    "thr": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
}
ABLATIONS = {
    "target_aware": {},
    "target_aware_target": {"b": 0, "c": 0, "e": 0},
    "target_aware_insults": {"a": 0},
}


def load_models():
    return {"distil": load_model(MODELS_DIR / "distilbert_msg"), "bart": BartTargets(TRAINED_DIR)}


def build_features(rows, models=None):
    # one row per message: DistilBERT score, target, profanity, insult counts
    models = models or load_models()
    texts = rows["text"].fillna("").tolist()
    out = rows[["id", "split", "has_profanity"]].copy().reset_index(drop=True)
    tok, model = models["distil"]
    out["distil"] = predict_scores(tok, model, texts, [""] * len(texts), False)
    bart = models["bart"].target_probs(texts, "trained")
    out[["p_player", "p_game", "p_none"]] = bart.values
    out["rule"] = [guess_target(t) for t in texts]
    bart_target = bart.idxmax(axis=1).str.replace("p_", "", regex=False).values
    rule3 = out["rule"].replace({"self": "none"})
    out["target"] = np.where(out["rule"] == "none", bart_target, rule3)
    out["person_insult"] = [int(has_person_insult(t)) for t in texts]
    counts = [insult_counts(t) for t in texts]
    out["strong"] = [s for s, _ in counts]
    out["mild"] = [m for _, m in counts]
    return out


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def combine(f, a, b, c, e):
    z = logit(f["distil"].values)
    player = (f["target"] == "player").values
    prof = f["has_profanity"].values == 1
    vent = ~player & prof & (f["person_insult"].values == 0)
    z = z - a * vent
    z = z + player * (b * f["strong"].values + c * f["mild"].values + e * prof)
    return 1 / (1 + np.exp(-z))


def lr_features(f):
    prof = f["has_profanity"].values
    p_player = (f["target"] == "player").astype(float).values
    return np.column_stack([
        logit(f["distil"].values), p_player, (f["target"] == "game").astype(float).values,
        prof, prof * (1 - p_player), f["strong"].values * p_player,
        f["mild"].values * p_player, f["person_insult"].values,
    ])


def tune(f, y, fixed):
    best = None
    names = list(GRID)
    grids = [[fixed[n]] if n in fixed else GRID[n] for n in names]
    for values in itertools.product(*grids):
        p = dict(zip(names, values))
        pred = (combine(f, p["a"], p["b"], p["c"], p["e"]) >= p["thr"]).astype(int)
        f1 = hostile_metrics(y, pred)["f1"]
        # ties: prefer the smaller change to DistilBERT
        key = (f1, -sum(p[n] for n in "abce"))
        if best is None or key > best[0]:
            best = (key, p)
    return best[1], best[0][0]


LR_KEYS = ["distil_logit", "target_player", "target_game", "profanity", "profanity_not_player",
           "strong_at_player", "mild_at_player", "person_insult"]


class TargetAwareScorer:
    """Score one message with the learned target-aware weights (the demo uses this)."""

    def __init__(self):
        lr = json.loads(PARAMS_JSON.read_text())["target_aware_lr"]
        self.weights = np.array([lr[k] for k in LR_KEYS])
        self.intercept = lr["intercept"]
        self.models = load_models()

    def score(self, text):
        rows = pd.DataFrame({"id": [0], "split": ["demo"], "text": [text],
                             "has_profanity": [int(has_profanity(text))]})
        f = build_features(rows, self.models)
        z = float(lr_features(f)[0] @ self.weights + self.intercept)
        r = f.iloc[0]
        return {
            "score": 1 / (1 + np.exp(-z)),
            "target": r["target"],
            "target_from": "rules" if r["rule"] != "none" else "BART",
            "target_probs": {t: float(r[f"p_{t}"]) for t in ("player", "game", "none")},
            "distil": float(r["distil"]),
            "profanity": bool(r["has_profanity"]),
            "reasons": self.reasons(text, r),
        }

    @staticmethod
    def reasons(text, r):
        out = []
        if r["rule"] != "none":
            cues = (find_cues(text, "player") or find_cues(text, "game")
                    or (["'me' after a verb"] if me_as_object(text) else find_cues(text, "self")))
            what = f"cue words: {', '.join(cues[:3])}" if cues else "only swearing / exclamations"
            out.append(f"target **{r['target']}** from the rules ({what})")
        else:
            p = r[f"p_{r['target']}"]
            out.append(f"no cue words, so BART decided: target **{r['target']}** ({p:.0%})")
        words = sorted(grams(text) & HOSTILE_WORDS)
        person = [w for w in words if w not in DESCRIBERS]
        if r["has_profanity"] and r["target"] != "player" and not person:
            out.append("swearing, but not aimed at a player: score pushed **down**")
        elif r["has_profanity"] and r["target"] == "player":
            out.append("swearing aimed at a player")
        if words and r["target"] == "player":
            out.append(f"insult / taunt words aimed at a player: {', '.join(words[:4])}: score pushed **up**")
        elif person:
            out.append(f"insult only a person can be called: {', '.join(person[:4])}")
        return out


if __name__ == "__main__":
    df = load_processed()
    sheet = pd.read_csv(LABELS_DIR / "tuning_sheet.csv")
    hostile_col = next(c for c in sheet.columns if c.startswith("hostile"))
    tuning_y = sheet[["id", hostile_col]].rename(columns={hostile_col: "y"}).dropna()
    rows = df[df["id"].isin(tuning_y["id"]) | (df["split"] == "test")]

    if FEATURES_CSV.exists():
        feats = pd.read_csv(FEATURES_CSV)
        print(f"using cached features in {FEATURES_CSV.relative_to(ROOT)} (delete to rebuild)")
    else:
        feats = build_features(rows)
        feats.to_csv(FEATURES_CSV, index=False)
    tun = tuning_y.merge(feats, on="id")
    y = tun["y"].astype(int).values
    test = feats[feats["split"] == "test"].reset_index(drop=True)

    base = hostile_metrics(y, (tun["distil"] >= 0.5).astype(int))
    print(f"\ntuning sheet (n={len(tun)}, {y.sum()} hostile)")
    print(f"  DistilBERT (message) alone      F1 {base['f1']:.3f}  P {base['precision']:.3f}  R {base['recall']:.3f}")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    params = {}
    for name, fixed in ABLATIONS.items():
        p, f1 = tune(tun, y, fixed)
        params[name] = p
        m = hostile_metrics(y, (combine(tun, p["a"], p["b"], p["c"], p["e"]) >= p["thr"]).astype(int))
        print(f"  {name:31s} F1 {m['f1']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  {p}")
        score = combine(test, p["a"], p["b"], p["c"], p["e"])
        pd.DataFrame({"id": test["id"], "score": score.round(4),
                      "pred": (score >= p["thr"]).astype(int)}).to_csv(
            PRED_DIR / f"{name}.csv", index=False)

    # learned version: logistic regression on the same features, fitted on the
    # tuning sheet. Its tuning score is 5-fold cross-validated (honest).
    lr = LogisticRegression(C=1.0, max_iter=1000)
    cv = cross_val_predict(lr, lr_features(tun), y, cv=5, method="predict_proba")[:, 1]
    m = hostile_metrics(y, (cv >= 0.5).astype(int))
    print(f"  {'target_aware_lr (5-fold CV)':31s} F1 {m['f1']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}")
    lr.fit(lr_features(tun), y)
    params["target_aware_lr"] = dict(zip(
        ["distil_logit", "target_player", "target_game", "profanity", "profanity_not_player",
         "strong_at_player", "mild_at_player", "person_insult"], lr.coef_[0].round(3).tolist()))
    params["target_aware_lr"]["intercept"] = round(float(lr.intercept_[0]), 3)
    score = lr.predict_proba(lr_features(test))[:, 1]
    pd.DataFrame({"id": test["id"], "score": score.round(4),
                  "pred": (score >= 0.5).astype(int)}).to_csv(PRED_DIR / "target_aware_lr.csv", index=False)

    PARAMS_JSON.write_text(json.dumps(params, indent=2))
    print(f"\nweights -> {PARAMS_JSON.relative_to(ROOT)}; predictions -> {PRED_DIR.relative_to(ROOT)}/")
    print("now run: python src/evaluate.py && python src/make_figures.py")
