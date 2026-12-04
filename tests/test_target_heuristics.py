# Checks on the rules that guess who a message is aimed at.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from target_heuristics import corrected_label, guess_target  # noqa: E402


def test_player_messages():
    for text in ["mid why did you dive", "pudge stop feeding", "this void is trash",
                 "report mid plz noooob", "stfu", "he is so bad"]:
        assert guess_target(text) == "player", text


def test_game_messages():
    for text in ["stupid valve", "fucking tree", "my shit is lagging", "this lag is insane"]:
        assert guess_target(text) == "game", text


def test_self_messages():
    for text in ["fuck i missed", "my bad", "wtf", "FUCKING HELL", "oh shit"]:
        assert guess_target(text) == "self", text


def test_no_cues_is_unknown():
    assert guess_target("go rosh now") != "player"
    assert guess_target("xyz") == "unknown"


def test_correction_only_flips_uninsulting_game_or_self():
    assert corrected_label(1, "game", "stupid valve") == 0
    assert corrected_label(1, "self", "fuck") == 0
    assert guess_target("me idiot?") == "player"
    assert corrected_label(1, "player", "mid noob") == 1
    assert corrected_label(0, "game", "lag") == 0
