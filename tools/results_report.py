"""Compare posted reels at the same age, in plain words.

    python -m tools.results_report <reels.csv> [--out RESULTS.md]

Reads one row per check. Reels are compared only at about 24 hours, 72 hours and
7 days, each platform on its own. It names a winner only with three or more reels
on each side, a real gap, and little chance of luck. Bad numbers are listed, never guessed.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import median

COLUMNS = ("checked_at posted_at platform film kind topic length_s link music hours_since_post views reach "
           "skip_rate_pct avg_watch_s likes comments saves shares reposts follows non_follower_pct top_countries").split()
NUMBERS = COLUMNS[9:21] + ["length_s"]
KINDS = {"simulation", "flyover", "narrated", "other"}
AGES = {"24 hours": (24, 18, 32), "72 hours": (72, 60, 84), "7 days": (168, 150, 192)}
MAIN = "72 hours"
ENOUGH, GAP, LUCK, CLEAR = 3, 1.3, 0.10, 0.02
EMPTY = {"", "-", "n/a", "na", "none", "not available"}


def number(text: str) -> float | None:
    """1,234 or 1.2K or 45%. None when empty. ValueError when it isn't a number."""
    t = (text or "").strip().lower()
    if t in EMPTY:
        return None
    m = re.fullmatch(r"(\d[\d,]*\.?\d*|\.\d+)\s*([km%]?)", t)
    if not m:
        raise ValueError(text)
    return float(m[1].replace(",", "")) * {"k": 1e3, "m": 1e6}.get(m[2], 1)


def when(text: str) -> datetime | None:
    t = re.sub(r"\s*(pacific|pst|pdt|pt)$", "", (text or "").strip(), flags=re.I)
    for form in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %I:%M %p",
                 "%b %d, %Y %I:%M %p", "%b %d, %Y, %I:%M %p", "%m/%d/%Y %H:%M", "%m/%d/%Y %I:%M %p"):
        try:
            return datetime.strptime(t, form)
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(t)
    except ValueError:
        return None


def read(path: Path) -> tuple[list[dict], list[str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        table = csv.DictReader(f)
        lost = [c for c in ("film", "platform", "views") if c not in (table.fieldnames or [])]
        if lost:
            raise SystemExit(f"{path.name} has no column called {', '.join(lost)}")
        raw = list(table)
    rows, wrong, seen = [], [], set()
    for line, r in enumerate(raw, 2):
        r = {k: (v or "").strip() for k, v in r.items() if isinstance(k, str) and not isinstance(v, list)}
        name = f"Row {line} ({r['film'] or 'no film name'})"
        if None in raw[line - 2]:
            wrong.append(f"{name}: too many cells. Put quotes around text that has a comma. Row left out.")
            continue
        for c in NUMBERS:
            try:
                r[c] = number(r.get(c, ""))
            except ValueError:
                wrong.append(f"{name}: {c} is \"{r[c]}\", not a number")
                r[c] = None
        for c in ("skip_rate_pct", "non_follower_pct"):
            if r[c] is not None and r[c] > 100:
                wrong.append(f"{name}: {c} is over 100")
                r[c] = None
        a, b = when(r.get("posted_at", "")), when(r.get("checked_at", ""))
        try:
            by_clock = (b - a).total_seconds() / 3600 if a and b else None
        except TypeError:  # one time has a zone and the other doesn't
            by_clock = None
        told = r["hours_since_post"]
        if by_clock is not None and told is not None and abs(by_clock - told) > 3:
            wrong.append(f"{name}: hours_since_post says {told:.0f}, the two dates say {by_clock:.0f}. Used the dates")
        age = by_clock if by_clock is not None else told
        if not r["film"] or not r["platform"] or r["views"] is None or age is None or age < 0:
            wrong.append(f"{name}: needs a film, a platform, views and its age. Row left out")
            continue
        r["age"], r["platform"], r["kind"] = age, r["platform"].lower(), r.get("kind", "").lower()
        r["topic"], r["music"] = r.get("topic", "").lower(), r.get("music", "")
        if r["kind"] not in KINDS:
            wrong.append(f"{name}: kind is \"{r['kind']}\". Use simulation, flyover, narrated or other")
            r["kind"] = ""
        r["reel"] = (r["platform"], r.get("link") or r["film"].lower())
        if (r["reel"], round(age)) in seen:
            wrong.append(f"{name}: this check is in the file twice. Row left out")
            continue
        seen.add((r["reel"], round(age)))
        rows.append(r)
    by_reel = defaultdict(list)
    for r in rows:
        by_reel[r["reel"]].append(r)
    for checks in by_reel.values():
        checks.sort(key=lambda r: r["age"])
        for a, b in zip(checks, checks[1:]):
            if b["views"] < a["views"]:
                wrong.append(f"{b['film']} on {b['platform']}: views go down between {a['age']:.0f} and {b['age']:.0f} hours")
    return rows, wrong


def at_age(rows: list[dict], age: str) -> list[dict]:
    """The one check of each reel that is nearest to this age."""
    target, low, high = AGES[age]
    best = {}
    for r in rows:
        if low <= r["age"] <= high and (r["reel"] not in best or abs(r["age"] - target) < abs(best[r["reel"]]["age"] - target)):
            best[r["reel"]] = r
    return sorted(best.values(), key=lambda r: -r["views"])


def per_thousand(r: dict, what: str) -> float | None:
    return None if r[what] is None or not r["views"] else 1000 * r[what] / r["views"]


def watched(r: dict) -> float | None:
    """Average watch time as a share of the film. Over 100% means people replay it."""
    return 100 * r["avg_watch_s"] / r["length_s"] if r["avg_watch_s"] and r["length_s"] else None


def luck(a: list[float], b: list[float]) -> float:
    """How often shuffling the reels between the two sides gives a split this lopsided."""
    both, n = a + b, len(a)
    wins = lambda x, y: sum((p > q) + 0.5 * (p == q) for p in x for q in y)
    middle = n * len(b) / 2
    seen = abs(wins(a, b) - middle)
    if comb(len(both), n) <= 20000:
        picks = combinations(range(len(both)), n)
    else:
        import random
        rng = random.Random(1)
        picks = (rng.sample(range(len(both)), n) for _ in range(4000))
    hits = total = 0
    for pick in picks:
        chosen = set(pick)
        total += 1
        hits += abs(wins([both[i] for i in chosen], [x for i, x in enumerate(both) if i not in chosen]) - middle) >= seen - 1e-9
    return hits / total


def length_band(r: dict) -> str:
    s = r["length_s"]
    return "" if s is None else "under 15 s" if s < 15 else "15 to 25 s" if s <= 25 else "over 25 s"


SPLITS = {"Kind": lambda r: r["kind"], "Topic": lambda r: r["topic"], "Length": length_band, "Music": lambda r: r["music"]}


def compare(rows: list[dict], label) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        if label(r):
            groups[label(r)].append(r)
    found, tests = [], len(groups) if len(groups) > 2 else 1
    for name, inside in groups.items():
        rest = [r for g, rs in groups.items() if g != name for r in rs]
        mine, other = [r["views"] for r in inside], [r["views"] for r in rest]
        out = {"name": name, "n": len(mine), "views": median(mine), "reels": frozenset(r["reel"] for r in inside), "says": ""}
        for key, get in (("shares", lambda r: per_thousand(r, "shares")), ("follows", lambda r: per_thousand(r, "follows")),
                         ("watched", watched)):
            known = [v for v in map(get, inside) if v is not None]
            out[key] = median(known) if known else None
        if not rest:
            out["says"] = "Nothing to compare with yet"
        elif min(len(mine), len(other)) < ENOUGH:
            out["says"] = f"Too few reels: needs {ENOUGH} on each side"
        else:
            # testing many groups finds "winners" by luck, so ask for more proof
            chance = min(1.0, luck(mine, other) * tests)
            ratio = (median(mine) + 1) / (median(other) + 1)
            gap = max(ratio, 1 / ratio)
            if chance <= LUCK + 1e-9 and gap >= GAP:
                sure = "Clearly" if chance <= CLEAR else "Probably"
                out["says"] = f"**{sure} {'better' if ratio > 1 else 'weaker'}**: {gap:.1f} times {'more' if ratio > 1 else 'fewer'} views than the rest"
                out["won"] = True
            else:
                out["says"] = "No real difference yet"
        found.append(out)
    return sorted(found, key=lambda g: -g["views"])


def tidy(v: float | None, end: str = "") -> str:
    return "" if v is None else f"{v:,.0f}{end}" if v >= 10 else f"{v:.1f}{end}"


def report(rows: list[dict], wrong: list[str], now: datetime | None = None) -> str:
    text = ["# Results", "", f"Made by `tools/results_report.py`, {(now or datetime.now()):%b %d, %Y, %I:%M %p}. Reels are compared only at the same age.", ""]
    if not rows:
        text += ["No numbers yet. Muse adds a row to `CHANNEL-DATA/reels.csv` at 24 hours, 72 hours and 7 days.", ""]
    for platform in sorted({r["platform"] for r in rows}):
        mine = [r for r in rows if r["platform"] == platform]
        main = at_age(mine, MAIN)
        splits = {s: compare(main, get) for s, get in SPLITS.items()}
        # with two groups the weaker one only repeats the news
        won = [(s, g) for s, gs in splits.items() for g in (gs[:1] if len(gs) == 2 else gs) if g.get("won")]
        text += [f"## {platform.capitalize()}: what we can say so far", ""]
        if won:
            text += [f"- {s}, {g['name']}: {g['says']} ({g['n']} reels)." for s, g in won]
        else:
            text += [f"- Nothing for certain yet: {len(main)} {'reel has' if len(main) == 1 else 'reels have'} a {MAIN} check. Don't change the plan because of one good or bad film."]
        for (s1, g1), (s2, g2) in combinations(won, 2):
            if s1 != s2 and len(g1["reels"] & g2["reels"]) >= 0.8 * len(g1["reels"] | g2["reels"]):
                text += [f"- **Careful:** {g1['name']} and {g2['name']} are almost the same reels, so we can't tell which one made the difference."]
        text += ["", f"### Groups at {MAIN}", ""]
        for s, groups in splits.items():
            if not groups:
                continue
            text += [f"| {s} | Reels | Middle views | Shares per 1,000 views | Follows per 1,000 views | Share of film watched | Verdict |", "|---|---|---|---|---|---|---|"]
            text += [f"| {g['name'].replace('|', '/')} | {g['n']} | {tidy(g['views'])} | {tidy(g['shares'])} | {tidy(g['follows'])} | {tidy(g['watched'], '%')} | {g['says']} |" for g in groups]
            text += [""]
        for age in AGES:
            reels = at_age(mine, age)
            if not reels:
                continue
            usual = median(r["views"] for r in reels)
            text += [f"### Every reel at {age}", "", "| Film | Kind | Views | Against our usual | Left early | Watched | Shares per 1,000 | Follows |", "|---|---|---|---|---|---|---|---|"]
            for r in reels:
                against = f"{r['views'] / usual:.1f} times" if usual and len(reels) >= ENOUGH else ""
                text.append(f"| {r['film'].replace('|', '/')} | {r['kind']} | {tidy(r['views'])} | {against} | {tidy(r['skip_rate_pct'], '%')} | {tidy(watched(r), '%')} | {tidy(per_thousand(r, 'shares'))} | {'' if r['follows'] is None else format(r['follows'], ',.0f')} |")
            text += [""]
    if rows:
        have = defaultdict(set)
        for r in rows:
            for age, (_, low, high) in AGES.items():
                if low <= r["age"] <= high:
                    have[r["reel"]].add(age)
        for reel in {r["reel"] for r in rows}:
            last = max((r for r in rows if r["reel"] == reel), key=lambda r: r["age"])
            for age, (_, _, high) in AGES.items():
                if last["age"] > high and age not in have[reel]:
                    wrong = [*wrong, f"{last['film']} on {last['platform']}: no {age} check. It can't be recovered, so leave it"]
        blank = Counter(c for r in rows for c in ("length_s", "topic", "shares", "avg_watch_s", "follows") if r[c] in (None, ""))
        wrong = [*wrong, *(f"{c} is empty in {n} of {len(rows)} rows" for c, n in blank.items())]
    if wrong:
        text += ["## For Muse to look at", "", *(f"- {w.rstrip('.')}." for w in wrong), ""]
    return "\n".join(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    text = report(*read(a.csv))
    if a.out:
        a.out.write_text(text, encoding="utf-8")
        print(a.out)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
