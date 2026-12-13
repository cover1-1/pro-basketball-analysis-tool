"""Rebuild Elo ratings from real game results.

    python build_ratings.py                     # this season, season-to-date
    python build_ratings.py --from 2026-10-21 --to 2026-12-13
    python build_ratings.py --dry-run           # show, do not write elo_ratings.json

Why this exists: the shipped ratings in ``elo_ratings.json`` were a hand-typed
table (OKC 1750, Boston 1470, Detroit 1663...), never derived from results.
``update_elo_from_recent`` only reaches back 3 days, which is fine for keeping
ratings current but cannot reconstruct a season. This script backfills from
ESPN's public scoreboard, which needs no API key.

Output is ``elo_ratings.json`` in the same schema the app already reads, plus a
``provenance`` block recording where the numbers came from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import requests

from analysis import EloRatingSystem, season_for

ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
DEFAULT_CACHE = os.path.join(".espn_cache", "scores.json")

# ESPN display names that differ from the names used by The Odds API, so the
# ratings key matches what the odds feed returns.
NAME_FIXES = {
    "LA Clippers": "LA Clippers",
    "Los Angeles Clippers": "LA Clippers",
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild Elo from real results")
    today = date.today()
    ap.add_argument("--from", dest="start",
                    default=f"{season_for(today)[:4]}-10-01",
                    help="first date, YYYY-MM-DD")
    ap.add_argument("--to", dest="end", default=today.isoformat(),
                    help="last date, YYYY-MM-DD")
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--refresh", action="store_true", help="ignore the cache")
    ap.add_argument("--out", default="elo_ratings.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the table, do not write the file")
    ap.add_argument("--start-elo", type=float, default=1505.0,
                    help="rating every team begins the season at")
    return ap.parse_args(argv)


def daterange(start: str, end: str) -> List[str]:
    first = datetime.fromisoformat(start).date()
    last = datetime.fromisoformat(end).date()
    days = []
    while first <= last:
        days.append(first.strftime("%Y%m%d"))
        first += timedelta(days=1)
    return days


def load_cache(path: str) -> Dict[str, list]:
    if os.path.exists(path):
        try:
            with open(path) as fh:
                return json.load(fh)
        except json.JSONDecodeError:
            return {}
    return {}


def save_cache(path: str, cache: Dict[str, list]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(cache, fh)
    os.replace(tmp, path)


def fetch_day(day: str) -> Optional[list]:
    """Completed games for one ESPN date, or None if the request failed."""
    try:
        response = requests.get(ESPN_URL, params={"dates": day}, timeout=25)
        if response.status_code != 200:
            return None
        events = response.json().get("events", [])
    except (requests.exceptions.RequestException, ValueError):
        return None

    games = []
    for event in events:
        status = event.get("status", {}).get("type", {})
        if not status.get("completed"):
            continue
        comp = (event.get("competitions") or [{}])[0]
        home = away = None
        for side in comp.get("competitors", []):
            team = side.get("team", {}).get("displayName")
            score = side.get("score")
            if team is None or score in (None, ""):
                continue
            team = NAME_FIXES.get(team, team)
            if side.get("homeAway") == "home":
                home = (team, int(float(score)))
            elif side.get("homeAway") == "away":
                away = (team, int(float(score)))
        if not home or not away:
            continue
        games.append({
            "id": event.get("id"),
            "date": event.get("date"),
            "home": home[0], "home_score": home[1],
            "away": away[0], "away_score": away[1],
        })
    return games


def collect(days: List[str], cache_path: str, refresh: bool) -> List[Dict]:
    cache = {} if refresh else load_cache(cache_path)
    games: List[Dict] = []
    fetched = 0

    for i, day in enumerate(days, 1):
        if day in cache and not refresh:
            games.extend(cache[day])
            continue
        result = fetch_day(day)
        if result is None:
            print(f"  {day}: request failed, skipping", file=sys.stderr)
            continue
        cache[day] = result
        games.extend(result)
        fetched += 1
        if fetched % 10 == 0:
            save_cache(cache_path, cache)
        time.sleep(0.1)
    save_cache(cache_path, cache)

    # ESPN can return the same game twice across adjacent dates; dedupe and order.
    seen, unique = set(), []
    for game in sorted(games, key=lambda g: g.get("date") or ""):
        key = game.get("id") or (
            game["date"], game["home"], game["away"], game["home_score"], game["away_score"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(game)
    return unique


def build(games: List[Dict], start_elo: float) -> EloRatingSystem:
    elo = EloRatingSystem()
    elo.ratings = {}
    records: Dict[str, List[int]] = {}
    points: Dict[str, List[int]] = {}

    for game in games:
        home, away = game["home"], game["away"]
        for team in (home, away):
            if not elo.has_rating(team):
                elo.initialize_team(team, start_elo)
                records[team] = [0, 0]
                points[team] = [0, 0]
        elo.update_ratings(home, away, game["home_score"], game["away_score"])

        won_home = game["home_score"] > game["away_score"]
        records[home][0 if won_home else 1] += 1
        records[away][1 if won_home else 0] += 1
        points[home][0] += game["home_score"]
        points[home][1] += game["away_score"]
        points[away][0] += game["away_score"]
        points[away][1] += game["home_score"]

    elo.processed_game_ids = {str(g.get("id")) for g in games if g.get("id")}
    elo._records = records
    elo._points = points
    return elo


def print_table(elo: EloRatingSystem, top: int = 30) -> None:
    rows = sorted(elo.ratings.items(), key=lambda kv: kv[1], reverse=True)
    print(f"{'#':>2}  {'team':<26} {'elo':>6} {'W-L':>8} {'net ppg':>8}")
    print("-" * 56)
    for i, (team, rating) in enumerate(rows[:top], 1):
        w, l = elo._records.get(team, [0, 0])
        pf, pa = elo._points.get(team, [0, 0])
        played = w + l
        net = (pf - pa) / played if played else 0.0
        print(f"{i:>2}  {team:<26} {rating:>6.0f} {f'{w}-{l}':>8} {net:>+8.1f}")


def main(argv=None) -> int:
    args = parse_args(argv)
    days = daterange(args.start, args.end)
    print(f"Fetching NBA results {args.start} -> {args.end} ({len(days)} days)")

    games = collect(days, args.cache, args.refresh)
    if not games:
        print("No completed games found in that range.", file=sys.stderr)
        return 1

    print(f"Found {len(games)} completed games")
    elo = build(games, args.start_elo)
    season = season_for(datetime.fromisoformat(args.end).date())
    elo.season = season

    print()
    print_table(elo)

    if args.dry_run:
        print("\n--dry-run: elo_ratings.json not written")
        return 0

    data = {
        "ratings": {k: round(v, 2) for k, v in elo.ratings.items()},
        "last_updated": datetime.now().isoformat(),
        "season": season,
        "k_factor": elo.k_factor,
        "home_advantage": elo.home_advantage,
        "processed_game_ids": sorted(elo.processed_game_ids),
        "provenance": {
            "source": "ESPN scoreboard backfill (build_ratings.py)",
            "date_range": [args.start, args.end],
            "games": len(games),
            "start_elo": args.start_elo,
            "records": {t: f"{w}-{l}" for t, (w, l) in elo._records.items()},
        },
    }
    with open(args.out, "w") as fh:
        json.dump(data, fh, indent=2)
    print(f"\nWrote {args.out} ({len(elo.ratings)} teams, {len(games)} games)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())