# Builds the Dota 2 term lists in resources/dota2/ that the target heuristics
# (who is the speaker talking to?) and the demo use.
#
#   heroes.csv  official hero names + the nicknames players actually type/say
#   items.csv   official item names + common short forms
#   abilities.csv  hero ability names ("duel", "shackles", "rage")
# Multiple nicknames in one cell are separated by "|".
#
# Official names come from odota/dotaconstants (pinned to one commit so the
# lists don't change under us). Nicknames are hand-written below and were
# checked against the hero tokens CONDA tags as "C" (character).
# game_lingo.csv is written by hand and is not touched by this script.
#
# Run: python src/build_dota_terms.py            (downloads, writes the CSVs)
#      python src/build_dota_terms.py --check    (only the CONDA coverage report)

import csv
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "resources" / "dota2"
RAW_DIR = ROOT / "data" / "raw"

DOTACONSTANTS_COMMIT = "3c962c20ddec8b9eb5f488c3da98aa92f408110f"
BASE_URL = ("https://raw.githubusercontent.com/odota/dotaconstants/"
            + DOTACONSTANTS_COMMIT + "/build/")

# Nicknames per hero, keyed by the internal name without "npc_dota_hero_".
# Includes the common misspellings seen in CONDA (e.g. "abbadon", "pugde").
HERO_ALIASES = {
    "abaddon": "abba abaddon abbadon abadon aba",
    "alchemist": "alch alche alchi alc alce alchemist",
    "ancient_apparition": "aa aaa apparition",
    "antimage": "am antimage anti-mage magina",
    "arc_warden": "arc zet",
    "axe": "axe",
    "bane": "bane",
    "batrider": "bat batrider",
    "beastmaster": "bm beast beastmaster",
    "bloodseeker": "bs bloodseeker seeker blood",
    "bounty_hunter": "bh bounty gondar",
    "brewmaster": "brew panda brewmaster",
    "bristleback": "bb bristle bristleback",
    "broodmother": "brood mother broodmother spider",
    "centaur": "cent centaur",
    "chaos_knight": "ck chaos",
    "chen": "chen",
    "clinkz": "clinkz clinks",
    "rattletrap": "clock clockwerk cw",
    "crystal_maiden": "cm crystal maiden rylai",
    "dark_seer": "ds seer",
    "dark_willow": "dw willow",
    "dawnbreaker": "dawn dawnbreaker db",
    "dazzle": "dazzle dazle",
    "death_prophet": "dp prophetess deaths",
    "disruptor": "disruptor disr",
    "doom_bringer": "doom",
    "dragon_knight": "dk dragon",
    "drow_ranger": "drow traxex",
    "earth_spirit": "earth kaolin",
    "earthshaker": "es shaker earthshaker",
    "elder_titan": "et elder titan",
    "ember_spirit": "ember xin",
    "enchantress": "ench encha enchantress",
    "enigma": "enigma nigma",
    "faceless_void": "void fv faceless",
    "grimstroke": "grim grimstroke",
    "gyrocopter": "gyro gyrocopter",
    "hoodwink": "hoodwink squirrel",
    "huskar": "huskar husk huska",
    "invoker": "invoker invo voker invok invoekr kael",
    "wisp": "io wisp",
    "jakiro": "jakiro jak thd",
    "juggernaut": "jugg jug jugger juggernaut yurnero",
    "keeper_of_the_light": "kotl keeper ezalor",
    "kez": "kez",
    "kunkka": "kunkka kunka admiral",
    "largo": "largo",
    "legion_commander": "lc legion legio tresdin",
    "leshrac": "lesh leshrac",
    "lich": "lich",
    "life_stealer": "naix ls lifestealer",
    "lina": "lina",
    "lion": "lion",
    "lone_druid": "ld druid syllabear",
    "luna": "luna",
    "lycan": "lycan",
    "magnataur": "magnus magnataur mag",
    "marci": "marci",
    "mars": "mars",
    "medusa": "dusa medusa",
    "meepo": "meepo",
    "mirana": "mirana potm miran mira",
    "monkey_king": "mk monkey",
    "morphling": "morph morphling",
    "muerta": "muerta",
    "naga_siren": "naga siren",
    "furion": "np furion prophet",
    "necrolyte": "necro necrophos",
    "night_stalker": "ns balanar stalker",
    "nyx_assassin": "nyx",
    "ogre_magi": "ogre om",
    "omniknight": "omni omniknight",
    "oracle": "oracle",
    "obsidian_destroyer": "od harbinger",
    "pangolier": "pango pangolier",
    "phantom_assassin": "pa mortred phantom",
    "phantom_lancer": "pl lancer",
    "phoenix": "phoenix phenix",
    "primal_beast": "pb primal",
    "puck": "puck",
    "pudge": "pudge pudg pugde pudga butcher",
    "pugna": "pugna",
    "queenofpain": "qop queen akasha",
    "razor": "razor",
    "riki": "riki riky",
    "ringmaster": "ringmaster",
    "rubick": "rubick rubic",
    "sand_king": "sk sandking crixalis",
    "shadow_demon": "sd",
    "nevermore": "sf nevermore",
    "shadow_shaman": "ss rhasta shaman",
    "silencer": "silencer silen",
    "skywrath_mage": "sky skywrath",
    "slardar": "slardar sladar slar",
    "slark": "slark",
    "snapfire": "snap snapfire",
    "sniper": "sniper snipe kardel",
    "spectre": "spectre spec",
    "spirit_breaker": "sb bara barathrum",
    "storm_spirit": "storm raijin",
    "sven": "sven",
    "techies": "techies techis",
    "templar_assassin": "ta templar lanaya",
    "terrorblade": "tb terror terrorblade",
    "tidehunter": "tide tidehunter",
    "shredder": "timber timbersaw rizzrack",
    "tinker": "tinker boush",
    "tiny": "tiny",
    "treant": "treant",
    "troll_warlord": "troll trolls",
    "tusk": "tusk tuskar",
    "abyssal_underlord": "underlord ul pitlord pit",
    "undying": "undying dirge",
    "ursa": "ursa",
    "vengefulspirit": "venge vengeful",
    "venomancer": "veno venomancer",
    "viper": "viper",
    "visage": "visage",
    "void_spirit": "voidspirit",
    "warlock": "warlock wl",
    "weaver": "weaver",
    "windrunner": "wr wind windranger windrunner",
    "winter_wyvern": "ww wyvern winter",
    "witch_doctor": "wd witch",
    "skeleton_king": "wk wraith skeleton",
    "zuus": "zeus zuus",
}

# Nicknames that are also everyday words or other slang ("np" = no problem,
# "bs" = bullshit, "mother", "blood"...). They stay in the lists but are marked,
# so the heuristics only count them when nothing else explains the word.
AMBIGUOUS = {"bs", "np", "sb", "bm", "ls", "ds", "et", "om", "wl", "pb", "db", "ul",
             "ss", "sd", "es", "aa", "aaa", "mother", "blood", "phantom", "witch",
             "wind", "winter", "dark", "night", "king", "death", "sky", "storm",
             "earth", "bat", "beast", "mag", "spec", "fly", "stick", "force",
             "heart", "pipe", "phase", "echo", "silver", "diff", "dust", "smoke",
             "boots", "bottle", "cheese", "seer", "dawn", "snap", "terror", "pit",
             "lancer", "prophet", "queen", "elder", "titan", "jak", "mira", "arc",
             "zet", "lich", "tiny", "axe", "doom", "void", "io", "tp", "mk", "ac",
             "se", "deso", "hex", "sheep"}

# Short forms players use for items. Keyed by dotaconstants item key.
ITEM_ALIASES = {
    "black_king_bar": "bkb",
    "blink": "blink",
    "ultimate_scepter": "aghs agha aghanim scepter",
    "aghanims_shard": "shard",
    "monkey_king_bar": "mkb",
    "mekansm": "mek meka mekansm",
    "guardian_greaves": "greaves",
    "hand_of_midas": "midas",
    "battle_fury": "bf bfury",
    "manta": "manta",
    "desolator": "deso",
    "assault": "ac assault",
    "shivas_guard": "shiva shivas",
    "sheepstick": "hex sheep sheepstick",
    "orchid": "orchid",
    "bloodthorn": "bloodthorn",
    "radiance": "radi radiance",
    "heart": "heart",
    "butterfly": "fly butterfly",
    "rapier": "rapier",
    "skadi": "skadi",
    "satanic": "satanic",
    "mask_of_madness": "mom",
    "blade_mail": "bm blademail",
    "force_staff": "force",
    "glimmer_cape": "glimmer",
    "eul": "euls eul",
    "cyclone": "euls",
    "travel_boots": "bots travels",
    "power_treads": "treads",
    "phase_boots": "phase",
    "arcane_boots": "arcanes",
    "tranquil_boots": "tranqs",
    "magic_wand": "wand stick",
    "bottle": "bottle",
    "gem": "gem",
    "smoke_of_deceit": "smoke",
    "dust": "dust",
    "ward_observer": "obs ward wards",
    "ward_sentry": "sentry sentries",
    "tpscroll": "tp",
    "aegis": "aegis",
    "cheese": "cheese",
    "refresher": "refresher",
    "linkens_sphere": "linkens linken",
    "lotus_orb": "lotus",
    "pipe": "pipe",
    "vanguard": "vanguard",
    "crimson_guard": "crimson",
    "echo_sabre": "echo",
    "silver_edge": "se silver",
    "invis_sword": "sb",
    "diffusal_blade": "diffusal diff",
    "maelstrom": "maelstrom",
    "mjollnir": "mjol mjollnir",
    "dagon": "dagon",
    "armlet": "armlet",
    "basher": "basher",
    "abyssal_blade": "abyssal",
    "heavens_halberd": "halberd",
    "sange_and_yasha": "sny",
    "kaya_and_sange": "kns",
    "yasha_and_kaya": "ynk",
    "octarine_core": "octarine",
    "boots": "boots",
}


def download(name):
    with urllib.request.urlopen(BASE_URL + name + ".json", timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def build_heroes():
    heroes = download("heroes")
    rows = []
    for hero in heroes.values():
        key = hero["name"].replace("npc_dota_hero_", "")
        official = hero["localized_name"]
        aliases = set(HERO_ALIASES.get(key, "").split())
        aliases.add(official.lower())
        rows.append({"hero": official, "key": key,
                     "roles": " ".join(hero.get("roles", [])),
                     "aliases": "|".join(sorted(aliases)),
                     "ambiguous": "|".join(sorted(aliases & AMBIGUOUS))})
        if key not in HERO_ALIASES:
            print("no nicknames written yet for:", official)
    rows.sort(key=lambda r: r["hero"])
    return rows


def build_items():
    items = download("items")
    rows = []
    for key, item in items.items():
        name = item.get("dname")
        if not name or key.startswith("recipe"):
            continue
        aliases = set(ITEM_ALIASES.get(key, "").split())
        aliases.add(name.lower())
        rows.append({"item": name, "key": key, "aliases": "|".join(sorted(aliases)),
                     "ambiguous": "|".join(sorted(aliases & AMBIGUOUS))})
    rows.sort(key=lambda r: r["item"])
    return rows


def build_abilities():
    abilities = download("abilities")
    hero_abilities = download("hero_abilities")
    rows = []
    for hero_name, info in hero_abilities.items():
        hero_key = hero_name.replace("npc_dota_hero_", "")
        for key in info.get("abilities", []):
            name = abilities.get(key, {}).get("dname")
            if not name or key.startswith("generic") or "hidden" in key:
                continue
            rows.append({"ability": name, "key": key, "hero": hero_key})
    rows.sort(key=lambda r: (r["hero"], r["ability"]))
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path.relative_to(ROOT)}")


def known_terms():
    # every single word we have in any of the three lists
    terms = set()
    for name, column in [("heroes.csv", "aliases"), ("items.csv", "aliases"),
                         ("abilities.csv", "ability"), ("game_lingo.csv", "term")]:
        path = OUT_DIR / name
        if not path.exists():
            continue
        for row in csv.DictReader(open(path, encoding="utf-8")):
            for phrase in row[column].lower().split("|"):
                terms.add(phrase.strip())
                terms.update(re.split(r"[\s'-]+", phrase))
    return terms


def coverage_report(min_count=5):
    # Which hero (C) and Dota (D) words that CONDA tagged are we missing?
    counts = {"C": Counter(), "D": Counter()}
    for name in ["CONDA_train.csv", "CONDA_valid.csv"]:
        for row in csv.DictReader(open(RAW_DIR / name, encoding="utf-8")):
            for word, tag in re.findall(r"(\S+) \(([CD])\)", row.get("slotTokens") or ""):
                counts[tag][word.lower()] += 1
    terms = known_terms()
    for tag, title in [("C", "hero words"), ("D", "Dota words")]:
        total = sum(counts[tag].values())
        covered = sum(n for w, n in counts[tag].items() if w in terms)
        missing = [f"{w}({n})" for w, n in counts[tag].most_common()
                   if n >= min_count and w not in terms]
        print(f"CONDA {title}: {covered}/{total} tagged tokens covered "
              f"({covered / total:.1%})")
        print(f"  missing (seen {min_count}+ times):", " ".join(missing) or "none")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--check" not in sys.argv:
        write_csv(OUT_DIR / "heroes.csv", build_heroes())
        write_csv(OUT_DIR / "items.csv", build_items())
        write_csv(OUT_DIR / "abilities.csv", build_abilities())
    coverage_report()
