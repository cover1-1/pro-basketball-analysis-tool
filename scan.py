"""Rank a whole day's NBA slate by expected profit.

    python scan.py                  # tonight's slate (US/Eastern "today")
    python scan.py --date 2026-12-12
    python scan.py --top 5 --verbose
    python scan.py --json > slate.json

Why this exists and why it is not just `analyze_game` in a loop:

* One API request per slate instead of one per game. The Odds API bills per
  request, so this is the difference between 1 and 12 calls per scan.
* Candidates from every game are pooled and sized **together**. Sizing each
  game separately would give each its own total-exposure cap, so a 12-game
  slate could risk 120% of the bankroll instead of 10%.

Ranking is by expected value in dollars. `--sort roi` ranks by EV per dollar
staked instead, which favours efficient small edges over large thin ones.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional

import strategy
from analysis import BettingAdvisor, Game, season_for


# ------------------------------------------------------------------ helpers

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Rank a slate by expected profit")
    ap.add_argument("--date", help="YYYY-MM-DD in --tz (default: all upcoming)")
    ap.add_argument("--tz", default="America/New_York",
                    help="timezone used to decide which day a game belongs to")
    ap.add_argument("--bankroll", type=float, default=1000.0)
    ap.add_argument("--sport", default="basketball_nba")
    ap.add_argument("--markets", default="h2h,spreads")
    ap.add_argument("--top", type=int, default=10, help="how many games to detail")
    ap.add_argument("--min-ev", type=float, default=0.0,
                    help="ignore games whose total EV is below this many dollars")
    ap.add_argument("--sort", choices=["ev", "roi", "edge"], default="ev")
    ap.add_argument("--weight", type=float, default=strategy.MODEL_WEIGHT,
                    help="trust in the model vs the market (0-1)")
    ap.add_argument("--min-edge", type=float, default=strategy.MIN_EDGE * 100,
                    help="minimum edge in percentage points")
    ap.add_argument("--verbose", action="store_true", help="show skipped bets")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--demo", action="store_true",
                    help="run on synthetic prices to test the script itself")
    return ap.parse_args(argv)


def game_day(commence: Optional[str], tz: str):
    """The calendar date of a game in the given timezone.

    A 03:00Z tip-off is the *previous* evening in US/Eastern, so grouping by the
    UTC date would put half a slate on the wrong day.
    """
    if not commence:
        return None
    try:
        stamp = datetime.fromisoformat(commence.replace("Z", "+00:00"))
    except ValueError:
        return None
    try:
        from zoneinfo import ZoneInfo
        stamp = stamp.astimezone(ZoneInfo(tz))
    except Exception:
        pass
    return stamp.date().isoformat()


def local_time(commence: Optional[str], tz: str) -> str:
    if not commence:
        return "?"
    try:
        stamp = datetime.fromisoformat(commence.replace("Z", "+00:00"))
        from zoneinfo import ZoneInfo
        return stamp.astimezone(ZoneInfo(tz)).strftime("%a %H:%M")
    except Exception:
        return commence


def demo_slate(advisor: Optional[BettingAdvisor] = None) -> List[Dict]:
    """Synthetic games so the script can be exercised without an API key."""
    advisor = advisor or BettingAdvisor(bankroll=1000.0)
    games = [
        Game("basketball_nba", "Boston Celtics", "New York Knicks", "demo_001",
             "2026-12-11T00:30:00Z"),
        Game("basketball_nba", "Denver Nuggets", "Los Angeles Lakers", "demo_002",
             "2026-12-11T03:00:00Z"),
        Game("basketball_nba", "Oklahoma City Thunder", "Washington Wizards", "demo_003",
             "2026-12-12T00:00:00Z"),
    ]
    return [{"game": g, "odds": advisor.get_mock_odds(g)} for g in games]


# ------------------------------------------------------------------ scoring

def score_slate(slate: List[Dict], advisor: BettingAdvisor, args) -> List[Dict]:
    """Pool every candidate, size once, then attribute results back to games."""
    pooled: List[strategy.Candidate] = []
    owner: List[int] = []          # index into slate for each pooled candidate
    predictions: List[Optional[Dict]] = []

    for i, entry in enumerate(slate):
        game = entry["game"]
        prediction = advisor.elo.predict_game(game.home_team, game.away_team)
        predictions.append(prediction)
        for cand in advisor.build_candidates(game, entry["odds"], prediction):
            pooled.append(cand)
            owner.append(i)

    sized = strategy.size_bets(
        pooled, advisor.bankroll,
        weight=args.weight,
        min_edge=args.min_edge / 100.0,
        max_total=strategy.MAX_TOTAL_EXPOSURE,
    )

    per_game: Dict[int, List[strategy.SizedBet]] = {}
    for idx, bet in zip(owner, sized):
        per_game.setdefault(idx, []).append(bet)

    rows: List[Dict] = []
    for i, entry in enumerate(slate):
        game = entry["game"]
        prediction = predictions[i]
        bets = per_game.get(i, [])
        live = [b for b in bets if b.rejected is None]
        skips = [b for b in bets if b.rejected is not None]

        ev_total = sum(b.ev_per_unit * b.stake for b in live)
        stake_total = sum(b.stake for b in live)
        rows.append({
            "game": game,
            "prediction": prediction,
            "bets": live,
            "skips": skips,
            "all": bets,
            "ev_total": ev_total,
            "stake_total": stake_total,
            "roi": (ev_total / stake_total) if stake_total else None,
            "best_edge": max((b.edge for b in live), default=None),
            "unknown": prediction["unknown_teams"] if prediction else [],
            "is_mock": any(b.is_mock for b in entry["odds"]),
        })
    return rows


def sort_rows(rows: List[Dict], method: str) -> List[Dict]:
    if method == "roi":
        key = lambda r: (r["roi"] if r["roi"] is not None else -9e9)
    elif method == "edge":
        key = lambda r: (r["best_edge"] if r["best_edge"] is not None else -9e9)
    else:
        key = lambda r: r["ev_total"]
    return sorted(rows, key=key, reverse=True)


# ------------------------------------------------------------------ output

def print_report(rows: List[Dict], args, quota: Optional[Dict] = None) -> None:
    if any(r["is_mock"] for r in rows):
        print("!! DEMO MODE: prices are synthetic. This ranking is NOT real.")
        print("!! Set ODDS_API_KEY (or drop --demo) before betting anything.\n")

    live_rows = [r for r in rows if r["bets"] and r["ev_total"] >= args.min_ev]
    ranked = sort_rows(live_rows, args.sort)
    dead = [r for r in rows if not r["bets"]]

    print(f"SLATE: {len(rows)} games | bankroll ${args.bankroll:,.0f} | "
          f"model weight {args.weight:.2f} | min edge {args.min_edge:.1f}%")
    print(f"Sorting by {args.sort.upper()}\n")

    if not ranked:
        print("No game produced a bet that cleared the filters.")
    else:
        header = (f"{'#':>2}  {'game':<44} {'EV $':>8} {'stake':>7} "
                  f"{'EV/$100':>8} {'edge':>7}  bets")
        print(header)
        print("-" * len(header))
        for i, r in enumerate(ranked, 1):
            g = r["game"]
            label = f"{g.away_team} @ {g.home_team}"
            if len(label) > 44:
                label = label[:41] + "..."
            roi = f"{r['roi']*100:+.1f}%" if r["roi"] is not None else "     -"
            edge = f"{r['best_edge']*100:+.1f}%" if r["best_edge"] else "    -"
            flag = " *" if r["unknown"] else ""
            print(f"{i:>2}  {label:<44} {r['ev_total']:>+8.2f} "
                  f"{r['stake_total']:>7.2f} {roi:>8} {edge:>7}  "
                  f"{len(r['bets'])}{flag}")

        total_ev = sum(r["ev_total"] for r in ranked)
        total_stake = sum(r["stake_total"] for r in ranked)
        print("-" * len(header))
        print(f"{'':>2}  {'TOTAL':<44} {total_ev:>+8.2f} {total_stake:>7.2f}")
        print(f"\nProjected profit if the model is right: ${total_ev:+.2f} "
              f"on ${total_stake:.2f} staked "
              f"({total_stake/args.bankroll*100:.1f}% of bankroll)")

        if any(r["unknown"] for r in ranked):
            print("\n* This game has a team with no Elo rating; its edge is built "
                  "on the 1500 default and is not trustworthy.")

    if dead:
        print(f"\n{len(dead)} game(s) had no qualifying bet:")
        for r in dead[:6]:
            g = r["game"]
            reasons = {b.rejected for b in r["all"] if b.rejected}
            reason = sorted(reasons)[0] if reasons else "no priced market"
            print(f"  - {g.away_team} @ {g.home_team}: {reason}")
        if len(dead) > 6:
            print(f"  ... and {len(dead) - 6} more")

    detailed = ranked[:args.top]
    if detailed:
        print(f"\n{'='*70}\nTOP {len(detailed)} IN DETAIL")
        for r in detailed:
            g = r["game"]
            print(f"\n{g.away_team} @ {g.home_team}  "
                  f"({local_time(g.commence_time, args.tz)})")
            p = r["prediction"]
            print(f"  Elo: {p['home_rating']:.0f} vs {p['away_rating']:.0f}  "
                  f"-> projected margin {p['projected_margin']:+.1f}, "
                  f"home {p['home_win_prob']*100:.1f}%")
            for b in r["bets"]:
                print(f"  BET {b.selection:<28} {b.book:<12} @ {b.price:.2f}  "
                      f"edge {b.edge*100:+.1f}%  "
                      f"stake ${b.stake:.2f}  EV ${b.ev_per_unit*b.stake:+.2f}")
            if args.verbose:
                for b in r["skips"]:
                    print(f"  skip {b.selection:<27} {b.price:.2f}  {b.rejected}")

    if quota:
        print(f"\nAPI quota remaining: {quota.get('remaining')}"
              f" (used: {quota.get('used')})")

    print("\nProbabilities are estimates, not edges you are owed. "
          "Track results with `python evaluate.py` before trusting them.")


def to_json(rows: List[Dict], args) -> str:
    payload = []
    for r in sort_rows([x for x in rows if x["bets"]], args.sort):
        g = r["game"]
        payload.append({
            "game_id": g.game_id,
            "matchup": f"{g.away_team} @ {g.home_team}",
            "commence_time": g.commence_time,
            "local_time": local_time(g.commence_time, args.tz),
            "mock": r["is_mock"],
            "unknown_teams": r["unknown"],
            "projected_margin": round(r["prediction"]["projected_margin"], 2),
            "home_win_prob": round(r["prediction"]["home_win_prob"], 4),
            "ev_total": round(r["ev_total"], 2),
            "stake_total": round(r["stake_total"], 2),
            "roi": round(r["roi"], 4) if r["roi"] is not None else None,
            "bets": [{
                "selection": b.selection,
                "market": b.market,
                "book": b.book,
                "price": round(b.price, 2),
                "fair_prob": round(b.fair_prob, 4),
                "prob": round(b.prob, 4),
                "edge": round(b.edge, 4),
                "stake": round(b.stake, 2),
                "ev": round(b.ev_per_unit * b.stake, 2),
            } for b in r["bets"]],
        })
    return json.dumps(payload, indent=2)


# ------------------------------------------------------------------ main

def build_rows(args):
    """Do all the noisy work (API calls, rating loads) and return the rows.

    Kept separate from output so ``--json`` can redirect every log line to
    stderr and leave stdout as clean, parseable JSON.
    """
    advisor = BettingAdvisor(bankroll=args.bankroll)
    advisor.bankroll = args.bankroll

    if args.demo:
        slate = demo_slate(advisor)
    else:
        if not os.environ.get("ODDS_API_KEY"):
            raise SystemExit("No ODDS_API_KEY. Set it in .env, or pass --demo to "
                             "test the script on synthetic prices.")
        slate = advisor.fetch_slate(sport=args.sport, markets=args.markets)

    if args.date:
        slate = [e for e in slate
                 if game_day(e["game"].commence_time, args.tz) == args.date]
        if not slate:
            print(f"No games found for {args.date} in {args.tz}.", file=sys.stderr)
            return [], getattr(advisor, "last_quota", None)

    rows = score_slate(slate, advisor, args)
    return rows, getattr(advisor, "last_quota", None)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.json:
        # Anything the advisor prints would corrupt the JSON on stdout.
        with contextlib.redirect_stdout(sys.stderr):
            rows, _quota = build_rows(args)
        sys.stdout.write(to_json(rows, args) + "\n")
        return 0

    try:
        rows, quota = build_rows(args)
    except SystemExit as error:
        print(str(error), file=sys.stderr)
        return 2
    except Exception as error:
        print(f"Could not fetch the slate: {error}", file=sys.stderr)
        return 1

    if not rows:
        return 0
    print_report(rows, args, quota=quota)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())