# Sanity checks on the Dota 2 term lists in resources/dota2/.
import csv
from pathlib import Path

DOTA_DIR = Path(__file__).resolve().parent.parent / "resources" / "dota2"


def read(name):
    with open(DOTA_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_every_hero_has_a_nickname():
    heroes = read("heroes.csv")
    assert len(heroes) >= 120
    for hero in heroes:
        assert hero["aliases"], hero["hero"]
        assert hero["hero"].lower() in hero["aliases"].split("|")


def test_common_nicknames_point_to_the_right_hero():
    owner = {}
    for hero in read("heroes.csv"):
        for alias in hero["aliases"].split("|"):
            owner.setdefault(alias, set()).add(hero["hero"])
    assert owner["am"] == {"Anti-Mage"}
    assert owner["sf"] == {"Shadow Fiend"}
    assert owner["qop"] == {"Queen of Pain"}
    assert owner["wr"] == {"Windranger"}


def test_game_lingo_values_are_valid():
    rows = read("game_lingo.csv")
    terms = [r["term"] for r in rows]
    assert len(terms) == len(set(terms)), "duplicate term"
    for row in rows:
        assert row["category"]
        assert row["target_hint"] in {"player", "self", "game", "none"}, row
        assert row["hostility_hint"] in {"friendly", "neutral", "hostile_signal"}, row
