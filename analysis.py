import json
import requests
from dataclasses import dataclass
from typing import List, Dict, Optional, Set
import statistics
import math
from ollama import chat, ChatResponse
from dotenv import load_dotenv
import datetime
import os

load_dotenv()

@dataclass
class Bet:
    """Represents a betting opportunity"""
    bet_type: str
    odds: float
    book: str
    implied_prob: float
    
@dataclass
class Game:
    """Represents a sports game"""
    sport: str
    home_team: str
    away_team: str
    game_id: str
    commence_time: Optional[str] = None


@dataclass(frozen=True)
class StrategyConfig:
    """Conservative guardrails for an unvalidated betting model.

    These values should be tuned only with walk-forward backtests; they are
    deliberately restrictive until the model has demonstrated calibration.
    """
    elo_weight: float = 0.35
    min_edge: float = 0.025
    min_expected_value: float = 0.02
    kelly_fraction: float = 0.125
    max_bet_fraction: float = 0.01

class EloRatingSystem:
    """Elo rating system for team strength estimation"""
    
    def __init__(self, k_factor: float = 20, home_advantage: float = 65):
        """
        Initialize Elo system
        k_factor: How much ratings change per game (higher = more volatile)
        home_advantage: Elo points added to home team (typically 50-100)
        """
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.ratings = {}  # team_name -> rating
        self.default_rating = 1500
        self.processed_game_ids: Set[str] = set()
        
    def get_rating(self, team: str) -> float:
        """Get team's current Elo rating"""
        return self.ratings.get(team, self.default_rating)
    
    def calculate_win_probability(self, team_a_rating: float, team_b_rating: float) -> float:
        """
        Calculate probability of team A beating team B
        Formula: 1 / (1 + 10^((Rb - Ra) / 400))
        """
        return 1 / (1 + 10 ** ((team_b_rating - team_a_rating) / 400))
    
    def predict_game(self, home_team: str, away_team: str) -> Dict:
        """Predict game outcome using Elo ratings"""
        home_rating = self.get_rating(home_team)
        away_rating = self.get_rating(away_team)
        
        # Add home advantage to home team
        adjusted_home_rating = home_rating + self.home_advantage
        
        home_win_prob = self.calculate_win_probability(adjusted_home_rating, away_rating)
        away_win_prob = 1 - home_win_prob
        
        return {
            "home_team": home_team,
            "away_team": away_team,
            "home_rating": home_rating,
            "away_rating": away_rating,
            "home_win_prob": home_win_prob,
            "away_win_prob": away_win_prob,
            "rating_diff": home_rating - away_rating,
            "adjusted_home_rating": adjusted_home_rating
        }
    
    def update_ratings(self, home_team: str, away_team: str, home_score: int, away_score: int):
        """
        Update Elo ratings after a game
        home_score/away_score: actual points scored (or 1/0 for win/loss)
        """
        home_rating = self.get_rating(home_team)
        away_rating = self.get_rating(away_team)
        
        # Determine actual outcome (1 = home win, 0 = away win, 0.5 = tie)
        if home_score > away_score:
            actual_outcome = 1.0
        elif home_score < away_score:
            actual_outcome = 0.0
        else:
            actual_outcome = 0.5
        
        # Calculate expected outcome
        adjusted_home_rating = home_rating + self.home_advantage
        expected_outcome = self.calculate_win_probability(adjusted_home_rating, away_rating)
        
        # Update ratings
        rating_change = self.k_factor * (actual_outcome - expected_outcome)
        
        self.ratings[home_team] = home_rating + rating_change
        self.ratings[away_team] = away_rating - rating_change
        
        return {
            "home_new_rating": self.ratings[home_team],
            "away_new_rating": self.ratings[away_team],
            "rating_change": rating_change
        }
    
    
    def initialize_team(self, team: str, rating: float = None):
        """Initialize or set a team's rating"""
        if rating is None:
            rating = self.default_rating
        self.ratings[team] = rating
    
    def get_top_teams(self, n: int = 10) -> List[tuple]:
        """Get top N teams by rating"""
        sorted_teams = sorted(self.ratings.items(), key=lambda x: x[1], reverse=True)
        return sorted_teams[:n]
    def update_elo_from_recent(self, sport: str = "basketball_nba", days_back: int = 3,
                               api_key: Optional[str] = None) -> int:
        """Apply newly completed games returned by The Odds API.

        The Scores API supports at most three days of historical results. Event
        IDs are persisted so refreshing the same window cannot double-count a
        game.
        """
        api_key = api_key or os.environ.get("ODDS_API_KEY")
        if not api_key:
            print("Skipping Elo update: set ODDS_API_KEY to fetch completed games.")
            return 0

        url = f"https://api.the-odds-api.com/v4/sports/{sport}/scores"
        days_back = min(max(days_back, 1), 3)
        params = {
            'apiKey': api_key,
            'daysFrom': days_back
        }
        try:
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
        except requests.exceptions.RequestException as error:
            print(f"Unable to update Elo ratings: {error}")
            return 0
        completed_games = response.json()
        updated_count = 0
        print(f"\nUpdating...")
        for game in completed_games:
            game_id = game.get("id")
            if game.get('completed') and not game_id:
                print("Skipping completed game with no event ID.")
                continue
            if game.get('completed') and game_id not in self.processed_game_ids:
                home_team = game['home_team']
                away_team = game['away_team']
                scores = game.get('scores')
                if scores and len(scores) >= 2:
                    home_score = next((s['score'] for s in scores if s['name'] == home_team), None)
                    away_score = next((s['score'] for s in scores if s['name']==away_team), None)
                    if home_score is not None and away_score is not None:
                        self.update_ratings(home_team, away_team, int(home_score), int(away_score))
                        self.processed_game_ids.add(game_id)
                        updated_count +=1
                        print(f" {away_team} @ {home_team}: {away_score}-{home_score}")
        if updated_count > 0:
            self.save_ratings()
        print(f"\nUpdated {updated_count} game(s).")
        return updated_count

    def save_ratings(self,filepath:str = "elo_ratings.json"):
        # save ratings to JSON file
        data = {
            "ratings":self.ratings,
            "last_updated":datetime.datetime.now().isoformat(),
            "k_factor" : self.k_factor,
            "home_advantage":self.home_advantage,
            "processed_game_ids": sorted(self.processed_game_ids)
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Elo ratings successfully saved to {filepath}")

    def load_ratings(self, filepath:str = "elo_ratings.json"):
        if not os.path.exists(filepath):
            print("No saved ratings found at this filepath")
            return False
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            self.ratings = data["ratings"]
            self.k_factor = data.get("k_factor", self.k_factor)
            self.home_advantage = data.get("home_advantage", self.home_advantage)
            self.processed_game_ids = set(data.get("processed_game_ids", []))
            last_updated = data.get("last_updated", "Unknown")
            print(f"Loaded Elo Ratings (last updated: {last_updated})")
            return True
        except Exception as e:
            print(f"error: {e}")
            return False  

class BettingAdvisor:
    """Main betting advisor class with AI analysis capabilities"""
    
    def __init__(self, bankroll: float = 1000.0, use_elo: bool = True,
                 strategy: StrategyConfig = StrategyConfig()):
        self.bankroll = bankroll
        self.bet_history = []
        self.use_elo = use_elo
        self.strategy = strategy
        self._using_mock_data = False
        
        # Initialize Elo system
        if self.use_elo:
            self.elo = EloRatingSystem(k_factor=20, home_advantage=65)
            if not self.elo.load_ratings():
                self._initialize_default_ratings()
                self.elo.save_ratings()
            else:
                print("loading saved ratings")
    
    def _initialize_default_ratings(self):
        """Initialize ratings for common NBA teams (based on 2024 performance)"""
        # template, prolly use historical data for actual elo ratings later on in production
        nba_ratings = {
            "Oklahoma City Thunder":1750,
            "Denver Nuggets": 1690,
            "Houston Rockets": 1670,
            "Detroit Pistons" : 1660,
            "Los Angeles Lakers" : 1650,
            "Cleveland Cavaliers":1640,
            "San Antonio Spurs" : 1630,
            "Minnesota Timberwolves" : 1610,
            "New York Knicks": 1600,
            "Miami Heat":1550,
            "Atlanta Hawks":1540,
            "Chicago Bulls": 1530,
            "Philadelphia 76ers":1520,
            "Golden State Warriors":1510,
            "Portland Trail Blazers":1500,
            "Milwaukee Bucks":1490,
            "Toronto Raptors":1480,
            "Boston Celtics":1470,
            "Phoenix Suns":1460,
            "Orlando Magic":1450,
            "Memphis Grizzlies":1425,
            "LA Clippers":1420,
            "Charlotte Hornets": 1420,
            "Sacramento Kings":1410,
            "Dallas Mavericks":1400,
            "Utah Jazz":1390,
            "New Orleans Pelicans":1380,
            "Brooklyn Nets":1370,
            "Indiana Pacers" : 1330,
            "Washington Wizards":1320
        }
        
        
        for team, rating in nba_ratings.items():
            self.elo.initialize_team(team, rating)

    @staticmethod
    def _mock_games() -> List[Game]:
        """Return demonstration games when live odds are unavailable."""
        return [
            Game("NFL", "Kansas City Chiefs", "Buffalo Bills", "nfl_001", "2025-11-10T18:00:00Z"),
            Game("NFL", "San Francisco 49ers", "Dallas Cowboys", "nfl_002", "2025-11-10T20:00:00Z"),
        ]
        
    def american_to_decimal(self, american_odds: int) -> float:
        """Convert American odds to decimal odds"""
        if american_odds > 0:
            return (american_odds / 100) + 1
        else:
            return (100 / abs(american_odds)) + 1
    
    def decimal_to_implied_prob(self, decimal_odds: float) -> float:
        """Convert decimal odds to implied probability"""
        return 1 / decimal_odds
    
    def calculate_kelly_criterion(self, win_prob: float, odds: float) -> float:
        """
        Calculate optimal bet size using Kelly Criterion
        Formula: (bp - q) / b
        where b = decimal odds - 1, p = win probability, q = 1 - p
        """
        if not 0 < win_prob < 1 or odds <= 1:
            return 0.0
        b = odds - 1
        q = 1 - win_prob
        kelly = (b * win_prob - q) / b
        
        # A small fractional Kelly plus a hard per-bet cap limits damage from
        # model error. Never use full Kelly without substantial calibration.
        return min(
            self.strategy.max_bet_fraction,
            max(0.0, kelly * self.strategy.kelly_fraction),
        )
    
    def calculate_expected_value(self, win_prob: float, odds: float, stake: float = 1) -> float:
        """Calculate expected value of a bet"""
        win_amount = stake * (odds - 1)
        loss_amount = stake
        ev = (win_prob * win_amount) - ((1 - win_prob) * loss_amount)
        return ev

    @staticmethod
    def no_vig_probabilities(odds: List[Bet]) -> Dict[tuple, float]:
        """Remove each book's moneyline margin before comparing probabilities."""
        by_book: Dict[str, List[Bet]] = {}
        for bet in odds:
            if bet.odds > 1 and bet.bet_type.endswith(" ML"):
                by_book.setdefault(bet.book, []).append(bet)

        fair: Dict[tuple, float] = {}
        for book, book_bets in by_book.items():
            raw = [1 / bet.odds for bet in book_bets]
            total = sum(raw)
            if len(book_bets) == 2 and total > 0:
                for bet, probability in zip(book_bets, raw):
                    fair[(book, bet.bet_type)] = probability / total
        return fair

    def consensus_market_probabilities(self, odds: List[Bet]) -> Dict[str, float]:
        """Return robust consensus no-vig probabilities across available books."""
        fair = self.no_vig_probabilities(odds)
        samples: Dict[str, List[float]] = {}
        for (_, bet_type), probability in fair.items():
            samples.setdefault(bet_type, []).append(probability)
        return {bet_type: statistics.median(values) for bet_type, values in samples.items()}

    def model_probability(self, elo_probability: float, market_probability: float) -> float:
        """Shrink Elo toward the no-vig market until backtests justify otherwise."""
        return (
            self.strategy.elo_weight * elo_probability
            + (1 - self.strategy.elo_weight) * market_probability
        )
    
    def fetch_odds_api(self, sport: str = "basketball_nba",
                       regions: str = "us", markets: str = "h2h,spreads",
                       api_key: Optional[str] = None) -> List[Game]:
        """
        Fetch odds from The Odds API 

        
        Args:
            sport: Sport key (e.g., 'americanfootball_nfl', 'basketball_nba')
            regions: Comma-separated regions (e.g., 'us', 'uk', 'eu')
            markets: Comma-separated markets (e.g., 'h2h', 'spreads', 'totals')
            api_key: Your Odds API key (or set ODDS_API_KEY environment variable)
        """
        
        # Try to get API key from parameter, environment variable, or use None
        import os
        if api_key is None:
            api_key = os.environ.get('ODDS_API_KEY')
        
        # If no API key, use mock data
        if not api_key:
            print("Note: Using mock data. To use real data:")
            print("  1. Get free API key from https://the-odds-api.com/")
            print("  2. Set environment variable: export ODDS_API_KEY='your_key_here'")
            print("  3. Or pass api_key parameter to this function\n")
            
            self._using_mock_data = True
            return self._mock_games()
        
        # Real API call
        try:
            url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds"
            params = {
                'apiKey': api_key,
                'regions': regions,
                'markets': markets,
                'oddsFormat': 'decimal'
            }
            
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            
            # Parse response into Game objects
            games = []
            for event in data:
                games.append(Game(
                    sport=sport,
                    home_team=event['home_team'],
                    away_team=event['away_team'],
                    game_id=event['id'],
                    commence_time=event['commence_time']
                ))
            
            print(f"Fetched {len(games)} games from The Odds API")
            print(f"Requests remaining: {response.headers.get('x-requests-remaining', 'Unknown')}")
            self._using_mock_data = False
            return games
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching from API: {e}")
            print("Falling back to mock data...\n")
            self._using_mock_data = True
            return self._mock_games()
    
    def get_mock_odds(self, game: Game, api_key: str = None) -> List[Bet]:
        """
        Get odds for a specific game
        If api_key provided, attempts to fetch real odds from The Odds API
        Otherwise generates mock odds for demonstration
        """
        import os
        if api_key is None:
            api_key = os.environ.get('ODDS_API_KEY')
        
        # If we have an API key, try to fetch real odds
        if api_key:
            try:
                url = f"https://api.the-odds-api.com/v4/sports/{game.sport.lower()}/odds"
                params = {
                    'apiKey': api_key,
                    'regions': 'us',
                    'markets': 'h2h,spreads',
                    'oddsFormat': 'decimal',
                    'eventIds': game.game_id
                }
                
                response = requests.get(url, params=params, timeout=15)
                response.raise_for_status()
                
                data = response.json()
                
                if data:
                    event = data[0]
                    bets = []
                    
                    for bookmaker in event.get('bookmakers', []):
                        book_name = bookmaker['title']
                        
                        for market in bookmaker.get('markets', []):
                            if market['key'] == 'h2h':  # Moneyline
                                for outcome in market['outcomes']:
                                    odds = outcome['price']
                                    bets.append(Bet(
                                        bet_type=f"{outcome['name']} ML",
                                        odds=odds,
                                        book=book_name,
                                        implied_prob=self.decimal_to_implied_prob(odds)
                                    ))
                    
                    if bets:
                        print(f"Fetched real odds from {len(set(b.book for b in bets))} bookmakers")
                        self._using_mock_data = False
                        return bets
                        
            except Exception as e:
                print(f"Could not fetch real odds: {e}")
                print("Using mock odds instead...\n")
        
        # Fallback to mock odds
        self._using_mock_data = True
        import random
        
        books = ["DraftKings", "FanDuel", "BetMGM"]
        bets = []
        
        for book in books:
            # Generate slightly different odds per book
            base_odds = random.uniform(1.8, 2.2)
            odds_variation = random.uniform(-0.1, 0.1)
            odds = base_odds + odds_variation
            
            bets.append(Bet(
                bet_type=f"{game.away_team} ML",
                odds=odds,
                book=book,
                implied_prob=self.decimal_to_implied_prob(odds)
            ))
            
            # Add home team odds
            home_odds = 2.4 - (odds - 1.8)
            bets.append(Bet(
                bet_type=f"{game.home_team} ML",
                odds=home_odds,
                book=book,
                implied_prob=self.decimal_to_implied_prob(home_odds)
            ))
        
        return bets
    
    def analyze_with_ai(self, game: Game, odds: List[Bet], elo_prediction: Optional[Dict] = None) -> Dict:
        """
        
        Using Ollama locally to analyze game
        Note: Still needs a lot of work
        """
        
        odds_summary = "\n".join([
            f"{bet.book}: {bet.bet_type} @ {bet.odds:.2f} (implied: {bet.implied_prob*100:.1f}%)"
            for bet in odds[:6]  # Show first 6 for brevity
        ])
        
        elo_info = ""
        if elo_prediction:
            elo_info = f"""
Elo Rating Analysis:
- {game.home_team}: {elo_prediction['home_rating']:.0f} rating
- {game.away_team}: {elo_prediction['away_rating']:.0f} rating
- Rating difference: {elo_prediction['rating_diff']:.0f} (favoring {'home' if elo_prediction['rating_diff'] > 0 else 'away'})
- Elo win probabilities:
  * {game.home_team}: {elo_prediction['home_win_prob']*100:.1f}%
  * {game.away_team}: {elo_prediction['away_win_prob']*100:.1f}%
"""
        
        prompt = f"""You are a professional sports betting analyst. Analyze this matchup:

Game: {game.away_team} @ {game.home_team}
Sport: {game.sport}
Time: {game.commence_time}

Current Odds:
{odds_summary}

{elo_info}

Provide analysis in JSON format with these fields:
{{
  "matchup_analysis": "2-3 sentence analysis of the matchup",
  "risk_factors": ["factor 1", "factor 2"],
  "confidence_level": "high/medium/low",
  "elo_vs_market": "brief comparison of Elo prediction vs market odds (if Elo data provided)"
}}

Do not estimate win probabilities, recommend wagers, or claim profitability.
Return ONLY valid JSON, no other text."""

        try: 
            response : ChatResponse = chat(model='gemma3:4b', messages=[{
                'role':'user',
                'content':prompt,
            },
            ])
            text = response.message.content.strip()
            if text.startswith('```'):
                text = text.split('```')[1]
                if text.startswith('json'):
                    text = text[4:]
                text = text.strip()
            analysis = json.loads(text)
            return analysis

     #       data = response.json()
     #       text = "".join([c["text"] for c in data["content"] if c["type"] == "text"])
     #       return json.loads(text.strip())
            
        except Exception as e:
            return {"error": f"AI analysis failed: {str(e)}"}
    
    def find_best_odds(self, bets: List[Bet], bet_type: str) -> Optional[Bet]:
        """Find the best odds for a specific bet type"""
        matching_bets = [b for b in bets if b.bet_type.lower() == bet_type.lower()]
        if not matching_bets:
            return None
        return max(matching_bets, key=lambda x: x.odds)
    
    def analyze_game(self, game: Game, verbose: bool = True) -> Dict:
        """Complete analysis of a game"""
        if verbose:
            print(f"\n{'='*60}")
            print(f"Analyzing: {game.away_team} @ {game.home_team}")
            print(f"{'='*60}\n")
        
        # Get Elo prediction if enabled
        elo_prediction = None
        if self.use_elo:
            elo_prediction = self.elo.predict_game(game.home_team, game.away_team)
            if verbose:
                print("ELO RATING ANALYSIS:")
                print(f"  {game.home_team}: {elo_prediction['home_rating']:.0f}")
                print(f"  {game.away_team}: {elo_prediction['away_rating']:.0f}")
                print(f"  Rating Difference: {elo_prediction['rating_diff']:.0f}")
                print(f"  Elo Win Probabilities:")
                print(f"    {game.home_team}: {elo_prediction['home_win_prob']*100:.1f}%")
                print(f"    {game.away_team}: {elo_prediction['away_win_prob']*100:.1f}%")
                print()
        
        # Get odds
        odds = self.get_mock_odds(game)
        
        # The LLM is explanatory only. It must never supply probabilities or
        # choose wagers; those decisions use deterministic, auditable logic.
        ai_analysis = self.analyze_with_ai(game, odds, elo_prediction)
        if "error" in ai_analysis:
            ai_analysis = {
                "matchup_analysis": "LLM commentary unavailable; model output only.",
                "value_bets": [],
                "risk_factors": [ai_analysis["error"]],
                "confidence_level": "low",
                "elo_vs_market": "",
            }

        recommendations = []
        market_probabilities = self.consensus_market_probabilities(odds)
        strategy_notes = []

        if self._using_mock_data:
            strategy_notes.append("No bets: odds are synthetic fallback data, not live prices.")
        elif not elo_prediction:
            strategy_notes.append("No bets: an Elo prediction is required for this strategy.")
        else:
            for team, elo_probability in (
                (game.home_team, elo_prediction["home_win_prob"]),
                (game.away_team, elo_prediction["away_win_prob"]),
            ):
                bet_type = f"{team} ML"
                market_probability = market_probabilities.get(bet_type)
                best_odds = self.find_best_odds(odds, bet_type)
                if market_probability is None or best_odds is None:
                    continue

                win_probability = self.model_probability(elo_probability, market_probability)
                edge = win_probability - market_probability
                ev_per_dollar = self.calculate_expected_value(win_probability, best_odds.odds)
                if edge < self.strategy.min_edge or ev_per_dollar < self.strategy.min_expected_value:
                    continue

                stake_fraction = self.calculate_kelly_criterion(win_probability, best_odds.odds)
                recommendations.append({
                    "bet": best_odds.bet_type,
                    "book": best_odds.book,
                    "odds": best_odds.odds,
                    "estimated_win_prob": win_probability,
                    "market_implied_prob": market_probability,
                    "elo_win_prob": elo_probability,
                    "elo_edge": elo_probability - market_probability,
                    "model_edge": edge,
                    "kelly_stake_pct": stake_fraction * 100,
                    "recommended_stake": self.bankroll * stake_fraction,
                    "expected_value": ev_per_dollar * 100,
                    "reasoning": (
                        "Model probability is a conservative Elo/market blend; "
                        "it cleared the configured edge and EV thresholds."
                    ),
                })

            if not recommendations:
                strategy_notes.append(
                    "No bets: no moneyline cleared the minimum edge and expected-value thresholds."
                )
        
        result = {
            "game": game,
            "elo_prediction": elo_prediction,
            "analysis": ai_analysis,
            "recommendations": recommendations,
            "all_odds": odds,
            "market_probabilities": market_probabilities,
            "strategy_notes": strategy_notes,
            "using_mock_data": self._using_mock_data,
        }
        
        if verbose:
            self.print_analysis(result)
        
        return result
    
    def print_analysis(self, result: Dict):
        """Pretty print analysis results"""
        analysis = result["analysis"]
        
        print("MATCHUP ANALYSIS:")
        print(f"  {analysis.get('matchup_analysis', 'N/A')}\n")
        
        print(f"CONFIDENCE: {analysis.get('confidence_level', 'N/A').upper()}\n")
        
        # Print Elo vs Market comparison if available
        if analysis.get('elo_vs_market'):
            print("ELO VS MARKET:")
            print(f"  {analysis['elo_vs_market']}\n")
        
        print("VALUE BETS IDENTIFIED:")
        if not result["recommendations"]:
            print("  None")
        for i, rec in enumerate(result["recommendations"], 1):
            print(f"\n  {i}. {rec['bet']}")
            print(f"     Book: {rec['book']}")
            print(f"     Odds: {rec['odds']:.2f}")
            print(f"     Market Implied Prob: {rec['market_implied_prob']*100:.1f}%")
            if rec.get('elo_win_prob'):
                print(f"     Elo Win Probability: {rec['elo_win_prob']*100:.1f}%")
                if rec.get('elo_edge'):
                    edge_pct = rec['elo_edge'] * 100
                    print(f"     Elo Edge: {edge_pct:+.1f}% {'✓ POSITIVE' if edge_pct > 0 else '✗ NEGATIVE'}")
            print(f"     Estimated Win Prob: {rec['estimated_win_prob']*100:.1f}%")
            print(f"     Kelly Stake: {rec['kelly_stake_pct']:.2f}% (${rec['recommended_stake']:.2f})")
            print(f"     Expected Value: ${rec['expected_value']:.2f} per $100 bet")
            print(f"     Reasoning: {rec['reasoning']}")

        for note in result.get("strategy_notes", []):
            print(f"\nSTRATEGY CHECK: {note}")
        
        print("\nRISK FACTORS:")
        for risk in analysis.get("risk_factors", []):
            print(f"  • {risk}")
        
        print(f"\n{'='*60}\n")
    
    def compare_books(self, odds: List[Bet]) -> Dict[str, List[Bet]]:
        """Compare odds across different books"""
        by_book = {}
        for bet in odds:
            if bet.book not in by_book:
                by_book[bet.book] = []
            by_book[bet.book].append(bet)
        return by_book
    
    def calculate_arbitrage(self, odds: List[Bet]) -> Optional[Dict]:
        """Check for arbitrage opportunities"""
        # Simplified arbitrage detection
        # In practice, you'd need to check all combinations
        bet_types = set(bet.bet_type for bet in odds)
        
        for bet_type in bet_types:
            matching = [b for b in odds if b.bet_type == bet_type]
            if len(matching) > 1:
                best = max(matching, key=lambda x: x.odds)
                worst = min(matching, key=lambda x: x.odds)
                
                # Check if there's significant line shopping value
                if (best.odds - worst.odds) > 0.1:
                    return {
                        "opportunity": "line_shopping",
                        "bet_type": bet_type,
                        "best_book": best.book,
                        "best_odds": best.odds,
                        "worst_book": worst.book,
                        "worst_odds": worst.odds,
                        "edge": best.odds - worst.odds
                    }
        return None


def main():
    """Main CLI interface"""
    print("=" * 60)
    print("AI-POWERED SPORTS BETTING ADVISOR")
    print("=" * 60)
    
    # Initialize advisor
    bankroll = float(input("\nEnter your bankroll ($): ") or "1000")
    use_elo = input("Use Elo rating system? (y/n): ").lower() != 'n'
    
    advisor = BettingAdvisor(bankroll=bankroll, use_elo=use_elo)
    
    print(f"\nBankroll set to: ${bankroll:.2f}")
    print(f"Elo ratings: {'Enabled' if use_elo else 'Disabled'}")
    
    if use_elo:
        print("\nUpdating Elo ratings from recent games...")
        advisor.elo.update_elo_from_recent(
            sport = "basketball_nba",
            days_back = 3
        )
        print("\nTop teams by Elo rating:")
        for i, (team, rating) in enumerate(advisor.elo.get_top_teams(5), 1):
            print(f"  {i}. {team}: {rating:.0f}")
    
    print("\nFetching games...")
    
    # Fetch games
    games = advisor.fetch_odds_api(sport="basketball_nba")
    
    print(f"\nFound {len(games)} games:\n")
    for i, game in enumerate(games, 1):
        print(f"{i}. {game.away_team} @ {game.home_team}")
    
    # Select game
    choice = int(input("\nSelect game to analyze (number): ")) - 1
    
    if 0 <= choice < len(games):
        selected_game = games[choice]
        analysis = advisor.analyze_game(selected_game)
        
        # Ask if user wants to see all odds
        show_all = input("\nShow all odds from all books? (y/n): ").lower() == 'y'
        if show_all:
            print("\nALL AVAILABLE ODDS:")
            by_book = advisor.compare_books(analysis["all_odds"])
            for book, bets in by_book.items():
                print(f"\n{book}:")
                for bet in bets:
                    print(f"  {bet.bet_type}: {bet.odds:.2f} ({bet.implied_prob*100:.1f}%)")
        
        # Check for arbitrage
        arb = advisor.calculate_arbitrage(analysis["all_odds"])
        if arb:
            print("\nLINE SHOPPING OPPORTUNITY DETECTED!")
            print(f"  {arb['bet_type']}")
            print(f"  Best: {arb['best_book']} @ {arb['best_odds']:.2f}")
            print(f"  Worst: {arb['worst_book']} @ {arb['worst_odds']:.2f}")
            print(f"  Edge: {arb['edge']:.2f} decimal points")
        
        # Option to update Elo ratings after game
        if use_elo:
            update = input("\nUpdate Elo ratings with game result? (y/n): ").lower() == 'y'
            if update:
                print(f"\nEnter final score:")
                home_score = int(input(f"  {selected_game.home_team}: "))
                away_score = int(input(f"  {selected_game.away_team}: "))
                
                result = advisor.elo.update_ratings(
                    selected_game.home_team,
                    selected_game.away_team,
                    home_score,
                    away_score
                )
                advisor.elo.processed_game_ids.add(selected_game.game_id)
                advisor.elo.save_ratings()
                
                print(f"\nElo ratings updated!")
                print(f"  {selected_game.home_team}: {result['home_new_rating']:.0f} ({result['rating_change']:+.1f})")
                print(f"  {selected_game.away_team}: {result['away_new_rating']:.0f} ({-result['rating_change']:+.1f})")
    else:
        print("Invalid selection")


if __name__ == "__main__":
    main()



