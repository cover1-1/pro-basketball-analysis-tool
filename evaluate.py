"""CLI for the bet ledger.

    python evaluate.py              # score what is already logged
    python evaluate.py --settle     # fill outcomes from final scores via the Odds API

Without this, "is the strategy profitable?" is answered by memory, and memory
remembers the wins.
"""

from __future__ import annotations

import argparse
import os
import sys

import ledger


def stats(path=None) -> None:
    print(ledger.format_report(ledger.report(path=path)))


def settle_from_api(path=None, days_back: int = 3) -> int:
    import requests

    api_key = os.environ.get("ODDS_API_KEY")
    if not api_key:
        print("Set ODDS_API_KEY to settle from final scores.", file=sys.stderr)
        return 0

    url = "https://api.the-odds-api.com/v4/sports/basketball_nba/scores"
    try:
        response = requests.get(url, params={"apiKey": api_key, "daysFrom": days_back},
                                timeout=15)
        response.raise_for_status()
    except requests.exceptions.RequestException as error:
        print(f"Could not fetch scores: {error}", file=sys.stderr)
        return 0

    winners = {}
    for game in response.json():
        if not game.get("completed") or not game.get("scores"):
            continue
        score = {s["name"]: int(s["score"]) for s in game["scores"]}
        home, away = game.get("home_team"), game.get("away_team")
        if home not in score or away not in score:
            continue
        winners[game["id"]] = home if score[home] > score[away] else away

    records = ledger.load(path)
    filled = ledger.settle(records, winners)
    if filled:
        ledger.save(records, path)
    print(f"Settled {filled} record(s) from {len(winners)} completed game(s).")
    return filled


def clv_check(path=None) -> None:
    """Show logged picks where a closing fair probability was recorded."""
    records = [r for r in ledger.load(path) if r.get("fair_close") is not None]
    if not records:
        print("No closing-line data yet. Record fair_close when logging a final bet.")
        return
    print(f"{'selection':40} {'taken':>7} {'close fair':>11} {'CLV':>8}")
    for r in records:
        clv = (float(r["prob"]) - float(r["fair_close"])) * 100
        print(f"{str(r.get('selection'))[:40]:40} {float(r['price']):>7.2f} "
              f"{float(r['fair_close'])*100:>10.1f}% {clv:>+7.1f}%")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score the bet ledger")
    parser.add_argument("--path", default=None, help="ledger path")
    parser.add_argument("--settle", action="store_true", help="fill outcomes from scores")
    parser.add_argument("--days-back", type=int, default=3)
    parser.add_argument("--clv", action="store_true", help="show closing-line value")
    args = parser.parse_args(argv)

    if args.settle:
        settle_from_api(args.path, args.days_back)
    if args.clv:
        clv_check(args.path)
    stats(args.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
