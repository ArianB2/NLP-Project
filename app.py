# Gradio demo: type a message (and optional chat history) and see what
# each model predicts, side by side.
#
# History: one line per message, oldest first, starting with self: / ally: / enemy:
#   ally: why did u dive
#   enemy: ez
# Lines with no prefix count as "ally:".
#
# Run: python app.py          (add --share on Colab to get a public link)
# Models that haven't been trained yet are just skipped.

import sys

import gradio as gr
import joblib
import pandas as pd

sys.path.insert(0, "src")
from common import MODELS_DIR, format_context, has_profanity

# ---- load whatever models exist ----
tfidf = None
if (MODELS_DIR / "tfidf_lr.joblib").exists():
    tfidf = joblib.load(MODELS_DIR / "tfidf_lr.joblib")

toxicbert = None
try:
    from toxicbert_baseline import load_toxicbert, toxicbert_scores
    toxicbert = load_toxicbert()
except Exception as e:
    print("toxic-bert not loaded:", e)

from train_distilbert import load_model, predict_scores
distil_msg = None
distil_ctx = None
if (MODELS_DIR / "distilbert_msg").exists():
    distil_msg = load_model(MODELS_DIR / "distilbert_msg")
if (MODELS_DIR / "distilbert_ctx").exists():
    distil_ctx = load_model(MODELS_DIR / "distilbert_ctx")


def parse_history(history):
    lines = []
    for line in (history or "").splitlines():
        line = line.strip()
        if not line:
            continue
        role, _, text = line.partition(":")
        if role.strip().lower() in ["self", "ally", "enemy"]:
            lines.append((role.strip().lower(), text.strip()))
        else:
            lines.append(("ally", line))
    return format_context(lines[-3:])  # same 3 lines as in training


def classify(message, history, use_ours):
    message = message.strip()
    if not message:
        return pd.DataFrame(), ""
    context = parse_history(history)

    # (group, model name, score or None if that model isn't trained yet)
    results = []
    if toxicbert is not None:
        tb = toxicbert_scores([message], *toxicbert).iloc[0]
        results.append(("current checker", "toxic-bert (Rule A)", tb["toxic"]))
        results.append(("current checker", "toxic-bert (Rule B)", max(tb["insult"], tb["threat"])))
    if tfidf is not None:
        results.append(("baseline", "TF-IDF + LR", tfidf.predict_proba([message])[0, 1]))

    # our hostility layer, only when the toggle is on
    if use_ours:
        msg_score = ctx_score = None
        if distil_msg is not None:
            msg_score = predict_scores(*distil_msg, [message], [""], False)[0]
        if distil_ctx is not None:
            ctx_score = predict_scores(*distil_ctx, [message], [context], True)[0]
        results.append(("ours", "DistilBERT (message)", msg_score))
        results.append(("ours", "DistilBERT (context)", ctx_score))

    rows = []
    for group, name, score in results:
        if score is None:
            prediction, score = "not trained yet", None
        else:
            prediction = "HOSTILE" if score >= 0.5 else "not hostile"
            score = round(float(score), 3)
        rows.append({"group": group, "model": name, "prediction": prediction, "score": score})
    info = (f"Profanity in message: {'yes' if has_profanity(message) else 'no'}  \n"
            f"Hostility layer: {'ON' if use_ours else 'OFF (current checkers only)'}")
    if use_ours:
        info += f"  \nContext given to the context model: {context or '(none)'}"
    return pd.DataFrame(rows), info


examples = [
    ["stupid valve", ""],
    ["report mid plz noooob", "ally: mid 0/7\nally: stop feeding"],
    ["nice ult genius", "ally: i missed the ult\nself: again"],
    ["fuck this tree", ""],
    ["noob :D", "ally: lol i died to creeps\nself: haha"],
    ["gg wp", "enemy: gg"],
]

with gr.Blocks(title="Beyond Profanity") as demo:
    gr.Markdown("# Beyond Profanity: Detecting Hostile Intent in Gaming Chat\n"
                "Hostile = aimed at another player. Swearing at the game, at yourself, "
                "or friendly banter should be **not hostile**.")
    with gr.Row():
        with gr.Column():
            message = gr.Textbox(label="Message")
            history = gr.Textbox(label="Chat history (optional, oldest first)", lines=4,
                                 placeholder="ally: mid 0/7\nenemy: ez")
            use_ours = gr.Checkbox(label="Turn on our hostility layer (context-aware DistilBERT)",
                                   value=False)
            button = gr.Button("Classify", variant="primary")
        with gr.Column():
            table = gr.Dataframe(label="Predictions (threshold 0.5)")
            info = gr.Markdown()
    gr.Examples(examples, inputs=[message, history])
    inputs = [message, history, use_ours]
    button.click(classify, inputs, [table, info])
    message.submit(classify, inputs, [table, info])
    use_ours.change(classify, inputs, [table, info])  # re-run when the toggle is flipped

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
