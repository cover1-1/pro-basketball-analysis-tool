import json
import os
import tempfile
import unittest

import scan
import strategy
from analysis import BettingAdvisor


def make_args(**kw):
    argv = ["--demo"]
    for key, value in kw.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return scan.parse_args(argv)


class DayBucketingTests(unittest.TestCase):
    def test_late_utc_game_belongs_to_previous_evening_in_new_york(self):
        # 03:00Z on Dec 12 is 22:00 on Dec 11 in US/Eastern.
        self.assertEqual(
            scan.game_day("2026-12-12T03:00:00Z", "America/New_York"), "2026-12-11")
        self.assertEqual(
            scan.game_day("2026-12-12T03:00:00Z", "UTC"), "2026-12-12")

    def test_missing_time_is_none(self):
        self.assertIsNone(scan.game_day(None, "America/New_York"))

    def test_bad_time_does_not_raise(self):
        self.assertIsNone(scan.game_day("not-a-date", "America/New_York"))


class PooledSizingTests(unittest.TestCase):
    def test_many_games_cannot_exceed_total_exposure(self):
        """A slate must be sized as one portfolio, not game by game."""
        candidates = [strategy.Candidate("h2h", f"T{i} ML", 3.0, "B", 0.60, 0.45)
                      for i in range(20)]
        sized = strategy.size_bets(candidates, 1000.0)
        live = [b for b in sized if b.rejected is None]
        total = sum(b.stake for b in live)
        self.assertLessEqual(total, 1000.0 * strategy.MAX_TOTAL_EXPOSURE + 1e-6)
        self.assertGreater(total, 0)

    def test_single_game_still_respects_per_bet_cap(self):
        candidates = [strategy.Candidate("h2h", "A ML", 3.0, "B", 0.90, 0.45)]
        sized = strategy.size_bets(candidates, 1000.0)
        self.assertLessEqual(sized[0].stake, 1000.0 * strategy.MAX_BET_FRACTION + 1e-9)


class ScoreSlateTests(unittest.TestCase):
    def setUp(self):
        os.environ.pop("ODDS_API_KEY", None)
        self.advisor = BettingAdvisor(bankroll=1000.0)
        self.args = make_args()

    def test_demo_slate_produces_rows_for_every_game(self):
        slate = scan.demo_slate()
        rows = scan.score_slate(slate, self.advisor, self.args)
        self.assertEqual(len(rows), len(slate))
        for row in rows:
            self.assertIn("ev_total", row)
            self.assertTrue(row["is_mock"])

    def test_missing_ratings_are_not_cumulative(self):
        """Each prediction must report only its own unknown teams."""
        slate = scan.demo_slate()
        scan.score_slate(slate, self.advisor, self.args)
        first = self.advisor.elo.predict_game("Boston Celtics", "Mystery Team")
        second = self.advisor.elo.predict_game("Boston Celtics", "New York Knicks")
        self.assertIn("Mystery Team", first["unknown_teams"])
        self.assertNotIn("Mystery Team", second["unknown_teams"])

    def test_sorting_orders_by_ev_descending(self):
        rows = scan.score_slate(scan.demo_slate(), self.advisor, self.args)
        ordered = scan.sort_rows(rows, "ev")
        evs = [r["ev_total"] for r in ordered]
        self.assertEqual(evs, sorted(evs, reverse=True))

    def test_ev_total_matches_stake_times_price(self):
        rows = scan.score_slate(scan.demo_slate(), self.advisor, self.args)
        for row in rows:
            expected = sum(b.ev_per_unit * b.stake for b in row["bets"])
            self.assertAlmostEqual(row["ev_total"], expected, places=9)


class JsonOutputTests(unittest.TestCase):
    def test_json_is_parseable_and_complete(self):
        args = make_args()
        advisor = BettingAdvisor(bankroll=1000.0)
        rows = scan.score_slate(scan.demo_slate(), advisor, args)
        payload = json.loads(scan.to_json(rows, args))

        self.assertEqual(len(payload), 3)
        game = payload[0]
        for key in ("matchup", "ev_total", "stake_total", "bets", "mock"):
            self.assertIn(key, game)
        if game["bets"]:
            bet = game["bets"][0]
            for key in ("selection", "price", "edge", "stake", "ev"):
                self.assertIn(key, bet)


class DateFilterTests(unittest.TestCase):
    def test_date_filter_selects_only_that_day(self):
        slate = scan.demo_slate()
        args = make_args(date="2026-12-11", top=1)
        filtered = [e for e in slate
                    if scan.game_day(e["game"].commence_time, args.tz) == args.date]
        self.assertTrue(filtered)
        for entry in filtered:
            self.assertEqual(
                scan.game_day(entry["game"].commence_time, args.tz), "2026-12-11")
        self.assertLess(len(filtered), len(slate), "filter should drop some games")


if __name__ == "__main__":
    unittest.main()