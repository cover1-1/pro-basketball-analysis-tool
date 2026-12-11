import os
import tempfile
import unittest

import ledger
import strategy
from analysis import BettingAdvisor, Bet, EloRatingSystem, Game, season_for
import scan_slate


class DevigTests(unittest.TestCase):
    def test_devig_removes_margin(self):
        probs = strategy.devig([1.91, 1.91])
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertAlmostEqual(probs[0], 0.5, places=6)

    def test_devig_rejects_invalid_price(self):
        self.assertIsNone(strategy.devig([1.0, 2.0]))
        self.assertIsNone(strategy.devig([2.0]))

    def test_fair_line_skips_partial_books(self):
        quotes = [
            strategy.Quote("h2h", "Boston Celtics", 1.9, "A"),
            strategy.Quote("h2h", "New York Knicks", 1.9, "A"),
            strategy.Quote("h2h", "Boston Celtics", 1.8, "B"),  # only one side
        ]
        fair = strategy.fair_line(quotes)
        self.assertAlmostEqual(fair[("h2h", None)]["boston celtics"], 0.5, places=6)


class TeamNameTests(unittest.TestCase):
    def test_aliases_collapse(self):
        self.assertEqual(strategy.canonical_team("LA Clippers"),
                         strategy.canonical_team("Los Angeles Clippers"))

    def test_same_team_handles_abbreviation(self):
        self.assertTrue(strategy.same_team("Lakers", "Los Angeles Lakers"))
        self.assertFalse(strategy.same_team("Lakers", "Boston Celtics"))


class KellyTests(unittest.TestCase):
    def test_kelly_is_capped(self):
        stake = strategy.kelly_fraction(0.99, 5.0)
        self.assertLessEqual(stake, strategy.MAX_BET_FRACTION + 1e-12)

    def test_no_edge_gives_zero_stake(self):
        self.assertEqual(strategy.kelly_fraction(0.5, 1.9), 0.0)


class SizingTests(unittest.TestCase):
    def _candidate(self, model_prob, fair_prob=0.5, price=2.0):
        return strategy.Candidate("h2h", "Home ML", price, "Book", model_prob, fair_prob)

    def test_weak_edge_is_rejected(self):
        bets = strategy.size_bets([self._candidate(0.52)], bankroll=1000)
        self.assertEqual(bets[0].stake, 0.0)
        self.assertIn("below", bets[0].rejected)

    def test_real_edge_is_blended_and_sized(self):
        bets = strategy.size_bets([self._candidate(0.60)], bankroll=1000)
        bet = bets[0]
        self.assertIsNone(bet.rejected)
        self.assertAlmostEqual(bet.prob, 0.5 * 0.60 + 0.5 * 0.5, places=9)
        self.assertGreater(bet.stake, 0)
        self.assertLessEqual(bet.stake, 1000 * strategy.MAX_BET_FRACTION + 1e-9)

    def test_total_exposure_is_capped(self):
        candidates = [self._candidate(0.85, 0.5, 2.0) for _ in range(10)]
        bets = strategy.size_bets(candidates, bankroll=1000)
        self.assertLessEqual(sum(b.stake for b in bets if b.rejected is None),
                             1000 * strategy.MAX_TOTAL_EXPOSURE + 1e-6)

    def test_negative_ev_is_rejected(self):
        # Huge model prob but a price too short to profit.
        bets = strategy.size_bets([self._candidate(0.60, 0.55, 1.4)], bankroll=1000)
        self.assertIsNotNone(bets[0].rejected)


class SpreadModelTests(unittest.TestCase):
    def test_equal_projection_is_coin_flip(self):
        self.assertAlmostEqual(strategy.margin_to_prob(0.0, 0.0), 0.5, places=9)

    def test_favorite_covers_more_often(self):
        self.assertGreater(strategy.margin_to_prob(8.0, -5.5), 0.5)
        self.assertLess(strategy.margin_to_prob(-8.0, 5.5), 0.5)


class EloTests(unittest.TestCase):
    def test_mov_update_scales_with_margin(self):
        blowout = EloRatingSystem()
        close = EloRatingSystem()
        for system in (blowout, close):
            system.initialize_team("A", 1500)
            system.initialize_team("B", 1500)
        big = blowout.update_ratings("A", "B", 120, 90)
        small = close.update_ratings("A", "B", 101, 100)
        self.assertGreater(big["rating_change"], small["rating_change"])

    def test_alias_updates_same_rating_key(self):
        system = EloRatingSystem()
        system.initialize_team("LA Clippers", 1500)
        system.update_ratings("Los Angeles Clippers", "Boston Celtics", 110, 100)
        self.assertEqual(len([k for k in system.ratings if "clipper" in k.lower()]), 1)

    def test_unknown_team_is_flagged(self):
        system = EloRatingSystem()
        system.initialize_team("A", 1500)
        prediction = system.predict_game("A", "Mystery Team")
        self.assertIn("Mystery Team", prediction["unknown_teams"])

    def test_season_label(self):
        import datetime
        self.assertEqual(season_for(datetime.date(2026, 2, 1)), "2025-26")
        self.assertEqual(season_for(datetime.date(2026, 11, 1)), "2026-27")


class AdvisorTests(unittest.TestCase):
    def test_no_vig_probabilities_sum_to_one_and_keep_names(self):
        advisor = BettingAdvisor(bankroll=1000)
        odds = [
            Bet("Home ML", 1.91, "Book", 1 / 1.91, "h2h", "Home"),
            Bet("Away ML", 1.91, "Book", 1 / 1.91, "h2h", "Away"),
        ]
        fair = advisor.no_vig_probabilities(odds)
        self.assertAlmostEqual(sum(fair.values()), 1.0, places=6)
        self.assertAlmostEqual(fair["Home"], 0.5, places=6)

    def test_kelly_honours_hard_cap(self):
        advisor = BettingAdvisor(bankroll=1000)
        self.assertEqual(advisor.calculate_kelly_criterion(0.90, 3.0),
                         strategy.MAX_BET_FRACTION)

    def test_mock_odds_are_flagged_and_deterministic(self):
        advisor = BettingAdvisor(bankroll=1000)
        os.environ.pop("ODDS_API_KEY", None)
        game = Game("basketball_nba", "Boston Celtics", "New York Knicks", "test-1")
        first = advisor.get_mock_odds(game)
        second = advisor.get_mock_odds(game)
        self.assertTrue(all(b.is_mock for b in first))
        self.assertEqual([b.odds for b in first], [b.odds for b in second])

    def test_analysis_marks_demo_mode(self):
        advisor = BettingAdvisor(bankroll=1000)
        os.environ.pop("ODDS_API_KEY", None)
        game = Game("basketball_nba", "Boston Celtics", "New York Knicks", "test-2")
        result = advisor.analyze_game(game, verbose=False)
        self.assertTrue(result["mock_data"])
        self.assertEqual(result["recommendations"], [],
                         "synthetic prices must never produce a pick")
        self.assertEqual(result["exposure"], 0.0)

    def test_arbitrage_needs_both_sides_under_one(self):
        advisor = BettingAdvisor(bankroll=1000)
        odds = [
            strategy.Quote("h2h", "A", 2.10, "Book1"),
            strategy.Quote("h2h", "B", 2.10, "Book2"),
        ]
        bets = [type("B", (), {"as_quote": lambda self=q: q, "is_mock": False})() for q in odds]
        self.assertEqual(advisor.calculate_arbitrage(bets), [])


class LedgerTests(unittest.TestCase):
    def test_brier_and_roi(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "log.jsonl")
            ledger.log_bet({"game_id": "1", "market": "h2h", "selection": "A",
                            "price": 2.0, "prob": 0.6, "fair_prob": 0.55, "stake": 10}, path)
            ledger.log_bet({"game_id": "1", "market": "h2h", "selection": "A",
                            "price": 2.0, "prob": 0.6, "fair_prob": 0.55, "stake": 10}, path)
            self.assertEqual(len(ledger.load(path)), 1, "duplicates must be ignored")

            records = ledger.load(path)
            ledger.settle(records, {"1": "A"})
            ledger.save(records, path)
            summary = ledger.report(path=path)

        self.assertEqual(summary["settled"], 1)
        self.assertAlmostEqual(summary["pnl"], 10.0)
        self.assertAlmostEqual(summary["roi"], 1.0)
        self.assertAlmostEqual(summary["model_brier"], 0.16)


class SlateScannerTests(unittest.TestCase):
    def test_global_sizing_cap_applies_to_all_games(self):
        candidates = [
            strategy.Candidate("h2h", "A ML", 2.0, "Book", 0.90, 0.50),
            strategy.Candidate("h2h", "B ML", 2.0, "Book", 0.90, 0.50),
        ]
        sized = strategy.size_bets(candidates, bankroll=1000)
        self.assertLessEqual(
            sum(bet.stake for bet in sized if bet.rejected is None),
            1000 * strategy.MAX_TOTAL_EXPOSURE + 1e-9,
        )

    def test_demo_slate_is_not_live(self):
        games = [Game("basketball_nba", "A", "B", "demo_001")]
        self.assertFalse(scan_slate._is_live_slate(games))


if __name__ == "__main__":
    unittest.main()
