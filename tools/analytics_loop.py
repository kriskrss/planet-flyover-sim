"""Post-publish analytics joiner and E1-E6 verdict engine (Rig v4 F7.1).

Joins experiment ledger JSONL rows (tools/ledger.py manifests) with local
metrics pulls (CSV or JSON: YouTube Studio / yt-dlp / instagram-cli
insights) by slug, variant_id, or title. Computes same-age cohort outlier
multiples (views/day at 3h, 24h, 7d buckets vs cohort median) and checks
the E1-E6 experiment thresholds from PLAN.md. Offline, no paid APIs.

Verdict thresholds (PLAN.md E1-E6, Dec 10 analytics):
  E1 hook:      median stayed_to_watch > 65%
  E2 news peg:  >= 2 of 4 news pegs at >= 3x same-age outlier multiple
  E3 length:    45s/60s cohort median multiple beats 30s (else keep 30s)
  E4 skip:      median IG skip_rate < 45%
  E5 saves:     median saves per 1K views >= 5
  E6 subs:      median subs per 1K views >= 2
Each verdict is PASS, FAIL, or INSUFFICIENT (fewer than 3 joined rows in
the cohort, per the same-age rule: more than 2 films).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

AGE_BUCKETS_H = (3.0, 24.0, 168.0)  # 3h, 24h, 7d
MIN_COHORT = 3


def load_ledger(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_metrics(path: str | Path) -> list[dict]:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with p.open(newline="", encoding="utf-8") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("rows") or data.get("media") or [data]
    return [dict(r) for r in data]


def _num(row: dict, *keys: str) -> float | None:
    for k in keys:
        v = row.get(k)
        if v is None or v == "":
            continue
        try:
            return float(str(v).replace(",", "").replace("%", ""))
        except ValueError:
            continue
    return None


def _key(row: dict) -> tuple[str, str]:
    return (str(row.get("slug") or "").strip().lower(),
            str(row.get("variant_id") or "").strip().lower())


def join(ledger: list[dict], metrics: list[dict]) -> list[dict]:
    """Join metrics onto ledger rows by slug+variant, slug, then title."""
    by_pair, by_slug, by_title = {}, {}, {}
    for m in metrics:
        by_pair[_key(m)] = m
        if m.get("slug"):
            by_slug.setdefault(str(m["slug"]).lower(), m)
        if m.get("title"):
            by_title.setdefault(str(m["title"]).strip().lower(), m)
    joined = []
    for row in ledger:
        m = (by_pair.get(_key(row))
             or by_slug.get(str(row.get("slug") or "").lower())
             or by_title.get(str(row.get("title") or "").strip().lower()))
        if m is None:
            continue
        out = dict(row)
        out["views"] = _num(m, "views", "view_count", "plays")
        out["age_hours"] = _num(m, "age_hours", "hours_since_publish")
        out["stayed_to_watch_pct"] = _num(m, "stayed_to_watch_pct", "stayed_to_watch")
        out["skip_rate_pct"] = _num(m, "skip_rate_pct", "skip_rate")
        out["likes"] = _num(m, "likes", "like_count")
        out["saves"] = _num(m, "saves", "saved")
        out["subs"] = _num(m, "subs", "subscribers_gained", "followers_gained")
        if out["views"] and out["age_hours"]:
            out["views_per_day"] = out["views"] / max(out["age_hours"], 0.01) * 24.0
        else:
            out["views_per_day"] = None
        joined.append(out)
    return joined


def age_bucket(age_hours: float | None) -> str | None:
    if age_hours is None:
        return None
    for b in AGE_BUCKETS_H:
        if age_hours <= b * 1.5:
            return f"{int(b)}h" if b < 168 else "7d"
    return "7d+"


def outlier_multiples(joined: list[dict]) -> list[dict]:
    """Same-age cohort multiple: views/day vs median of its age bucket."""
    buckets: dict[str, list[float]] = {}
    for r in joined:
        b = age_bucket(r.get("age_hours"))
        r["age_bucket"] = b
        if b and r.get("views_per_day"):
            buckets.setdefault(b, []).append(r["views_per_day"])
    medians = {b: statistics.median(v) for b, v in buckets.items() if v}
    for r in joined:
        med = medians.get(r.get("age_bucket") or "")
        r["outlier_multiple"] = (r["views_per_day"] / med
                                 if med and r.get("views_per_day") else None)
    return joined


def _median(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.median(vals) if vals else None


def _per_1k(rows: list[dict], key: str) -> float | None:
    vals = [r[key] / r["views"] * 1000.0 for r in rows
            if r.get(key) is not None and r.get("views")]
    return statistics.median(vals) if vals else None


def verdicts(joined: list[dict]) -> dict[str, dict[str, Any]]:
    def v(name: str, ok: bool | None, value: Any, threshold: str, n: int) -> dict:
        status = "INSUFFICIENT" if (ok is None or n < MIN_COHORT) else (
            "PASS" if ok else "FAIL")
        return {"experiment": name, "status": status, "value": value,
                "threshold": threshold, "n": n}

    stw = _median(joined, "stayed_to_watch_pct")
    pegs = [r for r in joined if r.get("is_news_peg")
            and r.get("outlier_multiple") is not None]
    peg_hits = sum(1 for r in pegs if r["outlier_multiple"] >= 3.0)
    by_len: dict[float, list[dict]] = {}
    for r in joined:
        if r.get("duration_sec") and r.get("outlier_multiple") is not None:
            by_len.setdefault(float(r["duration_sec"]), []).append(r)
    len_med = {d: _median(rs, "outlier_multiple") for d, rs in by_len.items()}
    long_best = max([m for d, m in len_med.items() if d >= 45 and m] or [None])
    short = len_med.get(30.0)
    skip = _median(joined, "skip_rate_pct")
    saves = _per_1k(joined, "saves")
    subs = _per_1k(joined, "subs")
    return {
        "E1": v("hook stayed-to-watch", None if stw is None else stw > 65.0,
                stw, "> 65%", len(joined)),
        "E2": v("news pegs >= 3x", None if not pegs else peg_hits >= 2,
                f"{peg_hits}/{len(pegs)}", ">= 2 of 4 pegs >= 3x",
                max(len(pegs), MIN_COHORT) if pegs else 0),
        "E3": v("45-60s beats 30s",
                None if (long_best is None or short is None) else long_best > short,
                {"30s": short, "45s+": long_best}, "45s+ median > 30s median",
                sum(len(rs) for rs in by_len.values())),
        "E4": v("IG skip rate", None if skip is None else skip < 45.0,
                skip, "< 45%", len(joined)),
        "E5": v("saves per 1K", None if saves is None else saves >= 5.0,
                saves, ">= 5/1K", len(joined)),
        "E6": v("subs per 1K", None if subs is None else subs >= 2.0,
                subs, ">= 2/1K", len(joined)),
    }


def report_markdown(joined: list[dict], verdict_map: dict) -> str:
    lines = ["# Analytics loop report", "",
             f"Joined rows: {len(joined)}", "",
             "| slug | variant | age | views/day | outlier x | stayed % | skip % |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(joined, key=lambda x: -(x.get("outlier_multiple") or 0)):
        def f(x, nd=2):
            return "-" if x is None else f"{x:.{nd}f}"
        lines.append(
            f"| {r.get('slug')} | {r.get('variant_id')} | {r.get('age_bucket')} "
            f"| {f(r.get('views_per_day'), 1)} | {f(r.get('outlier_multiple'))} "
            f"| {f(r.get('stayed_to_watch_pct'), 1)} | {f(r.get('skip_rate_pct'), 1)} |")
    lines += ["", "## E1-E6 verdicts", ""]
    for code, item in verdict_map.items():
        lines.append(f"- {code} {item['experiment']}: **{item['status']}** "
                     f"(value {item['value']}, threshold {item['threshold']}, n={item['n']})")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", default="data/experiment_ledger.jsonl")
    ap.add_argument("--metrics", required=True, help="metrics CSV or JSON")
    ap.add_argument("--out", default="out/analytics_report.md")
    args = ap.parse_args(argv)
    joined = outlier_multiples(join(load_ledger(args.ledger),
                                     load_metrics(args.metrics)))
    text = report_markdown(joined, verdicts(joined))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
