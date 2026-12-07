import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from analysis import Bet, BettingAdvisor, EloRatingSystem, Game


class EloRatingSystemTests(unittest.TestCase):
    def _response(self, payload):
        response = Mock()
        response.json.return_value = payload
        response.raise_for_status.return_value = None
        return response

    @patch("analysis.requests.get")
    def test_completed_game_is_only_applied_once(self, mock_get):
        game = {
            "id": "game-123",
            "completed": True,
            "home_team": "Home",
            "away_team": "Away",
            "scores": [{"name": "Home", "score": "100"}, {"name": "Away", "score": "90"}],
        }
        mock_get.return_value = self._response([game])
        ratings = EloRatingSystem()

        with patch.object(ratings, "save_ratings"):
            self.assertEqual(ratings.update_elo_from_recent(api_key="test-key"), 1)
        after_first_update = dict(ratings.ratings)
        self.assertEqual(ratings.update_elo_from_recent(api_key="test-key"), 0)
        self.assertEqual(ratings.ratings, after_first_update)

    def test_processed_game_ids_round_trip_with_ratings(self):
        ratings = EloRatingSystem()
        ratings.initialize_team("Home", 1600)
        ratings.processed_game_ids.add("game-123")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "ratings.json")
            ratings.save_ratings(path)

            loaded = EloRatingSystem()
            self.assertTrue(loaded.load_ratings(path))

        self.assertEqual(loaded.ratings["Home"], 1600)
        self.assertEqual(loaded.processed_game_ids, {"game-123"})

    @patch.dict(os.environ, {}, clear=True)
    def test_update_requires_an_api_key(self):
        ratings = EloRatingSystem()
        self.assertEqual(ratings.update_elo_from_recent(), 0)


class BettingStrategyTests(unittest.TestCase):
    def setUp(self):
        self.advisor = BettingAdvisor(use_elo=False)

    def test_no_vig_probabilities_remove_the_book_margin(self):
        odds = [
            Bet("Home ML", 1.80, "Book", 1 / 1.80),
            Bet("Away ML", 2.20, "Book", 1 / 2.20),
        ]
        fair = self.advisor.no_vig_probabilities(odds)

        self.assertAlmostEqual(fair[("Book", "Home ML")] + fair[("Book", "Away ML")], 1.0)
        self.assertLess(fair[("Book", "Home ML")], 1 / 1.80)

    def test_kelly_stake_is_hard_capped(self):
        self.assertEqual(self.advisor.calculate_kelly_criterion(0.90, 3.0), 0.01)

    @patch.object(BettingAdvisor, "analyze_with_ai")
    @patch.object(BettingAdvisor, "get_mock_odds")
    def test_synthetic_prices_never_create_recommendations(self, mock_odds, mock_ai):
        self.advisor.use_elo = True
        self.advisor.elo = EloRatingSystem()
        self.advisor.elo.initialize_team("Home", 1600)
        self.advisor.elo.initialize_team("Away", 1400)
        self.advisor._using_mock_data = True
        mock_odds.return_value = [
            Bet("Home ML", 2.0, "Book", 0.5),
            Bet("Away ML", 2.0, "Book", 0.5),
        ]
        mock_ai.return_value = {"matchup_analysis": "", "risk_factors": [], "confidence_level": "low"}

        result = self.advisor.analyze_game(Game("NBA", "Home", "Away", "game"), verbose=False)

        self.assertEqual(result["recommendations"], [])
        self.assertTrue(result["strategy_notes"])


if __name__ == "__main__":
    unittest.main()
