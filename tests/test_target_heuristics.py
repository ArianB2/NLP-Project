# Checks on the rules that guess who a message is aimed at.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from target_heuristics import corrected_label, guess_target, has_insult  # noqa: E402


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


def test_no_cues_is_none():
    assert guess_target("go rosh now") == "none"
    assert guess_target("xyz") == "none"


def test_map_words_need_a_complaint():
    assert guess_target("why rosh?") == "none"
    assert guess_target("no courier?") == "none"
    assert guess_target("fucking creeps") == "game"


def test_swearing_at_a_person_is_player():
    for text in ["bitch pls", "pussies", "slut", "Fucker bitch", "acc buyer", "free mmr"]:
        assert guess_target(text) == "player", text


def test_stretched_words():
    assert guess_target("EZZZZ") == "player"
    assert guess_target("fucking laggg") == "game"
    assert guess_target("noooob") == "player"


def test_me_after_a_verb_is_player():
    for text in ["1v1 me gay", "try t kill me", "dont hate me so much"]:
        assert guess_target(text) == "player", text
    for text in ["fuck me", "thats me", "my bad"]:
        assert guess_target(text) == "self", text


def test_nationality_is_a_target_not_an_insult():
    assert guess_target("russian") == "player"
    assert not has_insult("russian")
    assert has_insult("bitch pls")


def test_correction_only_flips_uninsulting_game_or_self():
    assert corrected_label(1, "game", "stupid valve") == 0
    assert corrected_label(1, "self", "fuck") == 0
    assert guess_target("me idiot?") == "player"
    assert corrected_label(1, "player", "mid noob") == 1
    assert corrected_label(0, "game", "lag") == 0
