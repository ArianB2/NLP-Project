

import shutil
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr
import pandas as pd

sys.path.insert(0, "src")
from common import format_context, has_profanity  
from openai_service import transcribe_file  
from target_aware import TargetAwareScorer  
from toxicbert_baseline import load_toxicbert, toxicbert_scores  
from train_distilbert import load_model, predict_scores 
from common import MODELS_DIR  

print("loading models (toxic-bert, DistilBERT, BART)...", flush=True)
toxicbert = load_toxicbert()
ours = TargetAwareScorer()                       
distil_ctx = load_model(MODELS_DIR / "distilbert_ctx")
print("ready", flush=True)

TARGET_TEXT = {"player": "another player", "game": "the game", "none": "nobody / themselves"}
RUNS_DIR = Path(__file__).resolve().parent / "data" / "demo_runs"
RUNS_CSV = RUNS_DIR / "demo_runs.csv"
AUDIO_DIR = RUNS_DIR / "audio"
SAVE_COLUMNS = ["run_id", "time", "source", "message", "history", "audio_file",
                "classifier_on", "has_profanity", "toxicbert_toxic", "toxicbert_insult_threat",
                "distilbert_msg", "distilbert_ctx", "ours_score", "ours_hostile", "ours_target",
                "ours_target_from", "p_player", "p_game", "p_none",
                "label_hostile", "label_target", "notes"]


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


def verdict(score):
    return "HOSTILE" if score >= 0.5 else "not hostile"


def run_models(message, history, use_ours):
    tb = toxicbert_scores([message], *toxicbert).iloc[0]
    rows = [
        ("toxic-bert (Rule A)", "current checker", tb["toxic"]),
        ("toxic-bert (Rule B)", "current checker", max(tb["insult"], tb["threat"])),
    ]
    r = ours.score(message)
    rows.append(("DistilBERT (message)", "fine-tuned on CONDA", r["distil"]))
    ctx = parse_history(history)
    rows.append(("DistilBERT (context)", "fine-tuned on CONDA",
                 predict_scores(*distil_ctx, [message], [ctx], True)[0]))
    if use_ours:
        rows.append(("Hostile-intent classifier", "ours", r["score"]))
    table = pd.DataFrame([{"model": name, "type": kind, "says": verdict(s), "score": round(float(s), 2)}
                          for name, kind, s in rows])
    r["toxicbert_insult_threat"] = float(max(tb["insult"], tb["threat"]))
    r["distil_ctx"] = float(rows[3][2])
    return table, tb["toxic"], r


def card(message, tb_score, r, use_ours):
    swear = "yes" if has_profanity(message) else "no"
    if not use_ours:
        return (f"### Current checker (toxic-bert): **{verdict(tb_score)}** ({tb_score:.2f})\n"
                f"Swearing in the message: **{swear}**  \n"
                f"_Hostile-intent classifier is OFF. Turn it on to see who the message is aimed at._")
    lines = [f"### Our classifier: **{verdict(r['score'])}** (score {r['score']:.2f})",
             f"Aimed at: **{TARGET_TEXT[r['target']]}**  ·  swearing: **{swear}**  ·  "
             f"toxic-bert says {verdict(tb_score)} ({tb_score:.2f})", "",
             "Why:"]
    lines += [f"- {reason}" for reason in r["reasons"]]
    return "\n".join(lines)


def classify(message, history, use_ours, log, clip):
    # button, Enter or microphone: score the message and add it to the session log
    message = (message or "").strip()
    if not message:
        return "", pd.DataFrame(), log, log_table(log)
    table, tb_score, r = run_models(message, history, use_ours)
    # it came from the microphone if it is still the text the last clip gave
    from_mic = bool(clip) and clip.get("text") == message
    now = datetime.now()
    log = log + [{
        # shown in the session table
        "message": message,
        "toxic-bert": f"{verdict(tb_score)} ({tb_score:.2f})",
        "DistilBERT": f"{verdict(r['distil'])} ({r['distil']:.2f})",
        "ours": (f"{verdict(r['score'])} ({r['score']:.2f}), aimed at {r['target']}"
                 if use_ours else "off"),
        # saved by "Save results"
        "saved": False,
        "run": {
            "run_id": now.strftime("%Y%m%d-%H%M%S-%f"), "time": now.isoformat(timespec="seconds"),
            "source": "microphone" if from_mic else "typed", "message": message,
            "history": history or "", "audio_path": clip.get("path") if from_mic else "",
            "classifier_on": int(use_ours), "has_profanity": int(r["profanity"]),
            "toxicbert_toxic": round(float(tb_score), 4),
            "toxicbert_insult_threat": round(r["toxicbert_insult_threat"], 4),
            "distilbert_msg": round(r["distil"], 4), "distilbert_ctx": round(r["distil_ctx"], 4),
            "ours_score": round(float(r["score"]), 4), "ours_hostile": int(r["score"] >= 0.5),
            "ours_target": r["target"], "ours_target_from": r["target_from"],
            **{f"p_{t}": round(p, 4) for t, p in r["target_probs"].items()},
            "label_hostile": "", "label_target": "", "notes": "",
        },
    }]
    return card(message, tb_score, r, use_ours), table, log, log_table(log)


def save_runs(log):
    # append every run of this session that isn't saved yet
    new = [entry for entry in log if not entry["saved"]]
    if not new:
        return log, "Nothing new to save."
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in new:
        run = dict(entry["run"])
        audio = run.pop("audio_path")
        run["audio_file"] = ""
        if audio and Path(audio).exists():
            AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            dest = AUDIO_DIR / f"{run['run_id']}{Path(audio).suffix or '.wav'}"
            shutil.copy(audio, dest)
            run["audio_file"] = str(dest.relative_to(RUNS_DIR.parent.parent))
        rows.append(run)
    pd.DataFrame(rows, columns=SAVE_COLUMNS).to_csv(
        RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False)
    log = [dict(entry, saved=True) for entry in log]
    total = len(pd.read_csv(RUNS_CSV))
    return log, (f"Saved {len(rows)} run(s) to `data/demo_runs/demo_runs.csv` ({total} in total). "
                 "Fill in label_hostile / label_target there to use them for training or evaluation.")


def rescore(message, history, use_ours):
    # switch flipped: show the same message again without adding to the log
    message = (message or "").strip()
    if not message:
        return "", pd.DataFrame()
    table, tb_score, r = run_models(message, history, use_ours)
    return card(message, tb_score, r, use_ours), table


def log_table(log):
    rows = [dict(entry, saved="yes" if entry["saved"] else "") for entry in log[::-1]]
    return pd.DataFrame(rows, columns=["message", "toxic-bert", "DistilBERT", "ours", "saved"])


def from_mic(audio_path, history, use_ours, log):
    # runs once the recording has been uploaded: transcribe, then classify.
    # (stop_recording fires before the upload finishes, so it gets no audio.)
    unchanged = (gr.update(), gr.update(), gr.update(), gr.update(), log, gr.update())
    if not audio_path:          # the clip was cleared
        return unchanged
    print(f"[mic] got a recording: {audio_path}", flush=True)
    try:
        text = transcribe_file(audio_path)
    except Exception as exc:
        print(f"[mic] speech-to-text failed: {exc}", flush=True)
        gr.Warning(f"Speech-to-text failed ({exc}). Type the message instead.")
        return unchanged
    print(f"[mic] transcript: {text!r}", flush=True)
    if not text:
        gr.Warning("Didn't catch any words. Try again a bit closer to the mic.")
        return unchanged
    clip = {"path": audio_path, "text": text}
    result, table, log, session = classify(text, history, use_ours, log, clip)
    return text, clip, result, table, log, session


examples = [
    ["fuck this tree", ""],
    ["Fuck, I missed that again.", ""],
    ["Stupid Valve, this lag is killing me.", ""],
    ["you are so bad at this game, uninstall", ""],
    ["ez noobs", "enemy: gg"],
    ["Why did you dive under their tower?", "ally: i died"],
    ["gg wp", "enemy: gg"],
]

with gr.Blocks(title="Beyond Profanity") as demo:
    gr.Markdown("# Beyond Profanity: Detecting Hostile Intent in Gaming Chat\n"
                "Hostile = aimed at another player. Swearing at the game, at yourself, "
                "or friendly banter is **not hostile**.")
    log = gr.State([])
    clip = gr.State(None)      # last microphone clip and its transcript
    with gr.Row():
        with gr.Column(scale=1):
            mic = gr.Audio(sources=["microphone"], type="filepath", elem_id="mic",
                           label="Speak: press Record, talk, then press Stop (■)")
            message = gr.Textbox(label="Message (from the microphone, or type it)")
            history = gr.Textbox(label="Chat history (optional, oldest first)", lines=3,
                                 placeholder="ally: mid 0/7\nenemy: ez",
                                 info="Only the DistilBERT (context) row uses this. Our "
                                      "classifier looks at the message alone.")
            use_ours = gr.Checkbox(label="Hostile-intent classifier ON", value=False)
            button = gr.Button("Classify", variant="primary")
            gr.Examples(examples, inputs=[message, history])
        with gr.Column(scale=1):
            result = gr.Markdown()
            table = gr.Dataframe(label="What each model says (threshold 0.5)")
    session = gr.Dataframe(label="This session (newest first)", wrap=True)
    with gr.Row():
        save = gr.Button("Save results")
        save_status = gr.Markdown()

    inputs = [message, history, use_ours, log, clip]
    outputs = [result, table, log, session]
    button.click(classify, inputs, outputs)
    message.submit(classify, inputs, outputs)
    mic.change(from_mic, [mic, history, use_ours, log], [message, clip] + outputs)
    use_ours.change(rescore, [message, history, use_ours], [result, table])
    save.click(save_runs, log, [log, save_status]).then(log_table, log, session)

# Gradio's recorder also has pause / resume, but a paused clip is never sent,
# so hide them: Record, then Stop is the only way through.
CSS = "#mic .pause-button, #mic .resume-button { display: none !important; }"

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv, css=CSS)
