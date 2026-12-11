"""Rank live NBA prices with the advisor's existing, conservative strategy.

This scanner does not place bets. It uses one slate-level sizing pass so the
portfolio exposure cap applies to the complete board rather than to each game.

Examples:
    python scan_slate.py --bankroll 1000
    python scan_slate.py --bankroll 1000 --refresh-ratings --log
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple

import strategy
from analysis import BettingAdvisor, Game, log_recommendations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank live NBA markets by model-estimated expected value."
    )
    parser.add_argument("--bankroll", type=float, required=True,
                        help="Bankroll used only for capped stake sizing.")
    parser.add_argument("--sport", default="basketball_nba",
                        help="The Odds API sport key (default: basketball_nba).")
    parser.add_argument("--refresh-ratings", action="store_true",
                        help="Update Elo from recent final scores before scanning.")
    parser.add_argument("--log", action="store_true",
                        help="Write qualifying pre-game picks to bet_log.jsonl.")
    return parser.parse_args()


def _is_live_slate(games: List[Game]) -> bool:
    """Reject the app's deliberate demo fallback; never rank fake prices."""
    return bool(games) and not any(game.game_id.startswith("demo_") for game in games)


def _format_matchup(game: Game) -> str:
    return f"{game.away_team} @ {game.home_team}"


def scan(bankroll: float, sport: str, refresh_ratings: bool = False,
         log: bool = False) -> int:
    if bankroll <= 0:
        print("Bankroll must be greater than zero.", file=sys.stderr)
        return 2
    if not os.environ.get("ODDS_API_KEY"):
        print("No live scan: set ODDS_API_KEY in .env first.", file=sys.stderr)
        return 2

    advisor = BettingAdvisor(bankroll=bankroll, use_elo=True)
    if refresh_ratings:
        advisor.elo.update_elo_from_recent(sport=sport, days_back=3)

    # One request returns every event and all h2h/spread prices. analysis.py
    # caches those event prices, avoiding a quota-consuming call per game.
    games = advisor.fetch_odds_api(sport=sport, markets="h2h,spreads")
    if not _is_live_slate(games):
        print("No live slate returned; refusing to rank demo or unavailable prices.", file=sys.stderr)
        return 1

    candidates: List[strategy.Candidate] = []
    owners: Dict[int, Tuple[Game, Dict]] = {}
    skipped = []
    for game in games:
        odds = advisor.fetch_game_odds(game)
        if not odds or any(bet.is_mock for bet in odds):
            skipped.append(f"{_format_matchup(game)} (no live prices)")
            continue

        prediction = advisor.elo.predict_game(game.home_team, game.away_team)
        if prediction["unknown_teams"]:
            skipped.append(
                f"{_format_matchup(game)} (missing Elo: {', '.join(prediction['unknown_teams'])})"
            )
            continue

        game_candidates = advisor.build_candidates(game, odds, prediction)
        for candidate in game_candidates:
            candidates.append(candidate)
            owners[id(candidate)] = (game, prediction)

    # Crucially, do this once after collecting the board. Calling size_bets per
    # game would allow MAX_TOTAL_EXPOSURE for every game on the slate.
    sized = strategy.size_bets(candidates, bankroll)
    qualifying = [(index, bet) for index, bet in enumerate(sized) if bet.rejected is None]
    qualifying.sort(
        key=lambda item: (item[1].stake * item[1].ev_per_unit,
                          item[1].ev_per_unit, item[1].edge),
        reverse=True,
    )

    print("\nLIVE SLATE SCAN — model estimates, not guaranteed profits")
    print(f"Games scanned: {len(games)} | candidates: {len(candidates)} | "
          f"qualified: {len(qualifying)}")
    print(f"Sizing: {strategy.KELLY_FRACTION:.0%} Kelly, "
          f"{strategy.MAX_BET_FRACTION:.0%} max per bet, "
          f"{strategy.MAX_TOTAL_EXPOSURE:.0%} max slate exposure\n")

    if not qualifying:
        print("No live market cleared the configured edge and EV gates.")
    else:
        print(f"{'Matchup':38} {'Pick':28} {'Book':16} {'Odds':>6} "
              f"{'Edge':>7} {'EV/$100':>9} {'Stake':>9} {'Est. EV':>9}")
        print("-" * 132)
        for index, bet in qualifying:
            # size_bets preserves candidate order, so recover the game using
            # the matching index rather than selection text (which can repeat).
            game, _ = owners[id(candidates[index])]
            expected = bet.stake * bet.ev_per_unit
            print(f"{_format_matchup(game)[:38]:38} {bet.selection[:28]:28} "
                  f"{bet.book[:16]:16} {bet.price:>6.2f} {bet.edge*100:>+6.1f}% "
                  f"${bet.ev_per_unit*100:>7.2f} ${bet.stake:>7.2f} ${expected:>7.2f}")

    if skipped:
        print("\nSkipped:")
        for reason in skipped:
            print(f"  - {reason}")

    if log and qualifying:
        by_game: Dict[str, List[strategy.SizedBet]] = {}
        for index, bet in qualifying:
            game, _ = owners[id(candidates[index])]
            by_game.setdefault(game.game_id, []).append(bet)
        written = 0
        for game in games:
            recommendations = by_game.get(game.game_id, [])
            if recommendations:
                written += log_recommendations({
                    "game": game,
                    "recommendations": recommendations,
                    "mock_data": False,
                })
        print(f"\nLogged {written} pre-game pick(s). Settle later with: python evaluate.py --settle")

    return 0


def main() -> int:
    args = parse_args()
    return scan(args.bankroll, args.sport, args.refresh_ratings, args.log)


if __name__ == "__main__":
    raise SystemExit(main())
