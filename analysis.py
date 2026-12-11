import json
import requests
from dataclasses import dataclass
from typing import List, Dict, Optional, Set
import statistics
import math
from dotenv import load_dotenv
import datetime
import os

import elo as elo_math
import ledger
import strategy

try:  # Ollama is optional: the model must never be required to price a bet.
    from ollama import chat, ChatResponse
except Exception:  # pragma: no cover - depends on the host install
    chat = None
    ChatResponse = None

load_dotenv()

@dataclass
class Bet:
    """Represents a betting opportunity"""
    bet_type: str
    odds: float
    book: str
    implied_prob: float
    market: str = "h2h"
    selection: str = ""
    point: Optional[float] = None
    is_mock: bool = False

    def as_quote(self) -> "strategy.Quote":
        return strategy.Quote(
            market=self.market,
            selection=self.selection or self.bet_type,
            price=self.odds,
            book=self.book,
            point=self.point,
        )
    
@dataclass
class Game:
    """Represents a sports game"""
    sport: str
    home_team: str
    away_team: str
    game_id: str
    commence_time: Optional[str] = None

def season_for(day: Optional[datetime.date] = None) -> str:
    """NBA season label, e.g. a date in Feb 2026 belongs to '2025-26'."""
    day = day or datetime.date.today()
    start_year = day.year if day.month >= 9 else day.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


class EloRatingSystem:
    """Elo rating system for team strength estimation

    Ratings are keyed by team name but compared through ``canonical_team`` so
    "LA Clippers" and "Los Angeles Clippers" cannot drift into two different
    strengths for the same team.
    """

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
        self.season = season_for(datetime.date.today())
        self.unknown_teams: Set[str] = set()

    def _find_key(self, team: str) -> Optional[str]:
        if team in self.ratings:
            return team
        target = strategy.canonical_team(team)
        for key in self.ratings:
            if strategy.canonical_team(key) == target:
                return key
        return None

    def has_rating(self, team: str) -> bool:
        return self._find_key(team) is not None

    def get_rating(self, team: str) -> float:
        """Get team's current Elo rating, or the league default if unknown."""
        key = self._find_key(team)
        if key is None:
            self.unknown_teams.add(team)
            return self.default_rating
        return self.ratings[key]

    def league_average(self) -> float:
        if not self.ratings:
            return self.default_rating
        return statistics.mean(self.ratings.values())
    
    def calculate_win_probability(self, team_a_rating: float, team_b_rating: float) -> float:
        """
        Calculate probability of team A beating team B
        Formula: 1 / (1 + 10^((Rb - Ra) / 400))
        """
        return 1 / (1 + 10 ** ((team_b_rating - team_a_rating) / 400))
    
    def predict_game(self, home_team: str, away_team: str) -> Dict:
        """Predict win probabilities and a projected margin using Elo ratings."""
        # Per-prediction, not cumulative: a slate scan calls this once per game
        # and must not inherit missing-team warnings from earlier games.
        self.unknown_teams = set()
        home_rating = self.get_rating(home_team)
        home_rating = self.get_rating(home_team)
        away_rating = self.get_rating(away_team)

        # Home advantage is the only adjustment applied here. Rest and travel
        # would belong in a separate feature, not folded into this number.
        adjusted_home_rating = home_rating + self.home_advantage

        home_win_prob = self.calculate_win_probability(adjusted_home_rating, away_rating)
        away_win_prob = 1 - home_win_prob

        rating_diff = adjusted_home_rating - away_rating
        projected_margin = rating_diff / strategy.ELO_PER_POINT

        return {
            "home_team": home_team,
            "away_team": away_team,
            "home_rating": home_rating,
            "away_rating": away_rating,
            "home_win_prob": home_win_prob,
            "away_win_prob": away_win_prob,
            "rating_diff": rating_diff,
            "adjusted_home_rating": adjusted_home_rating,
            "projected_margin": projected_margin,
            "unknown_teams": sorted(self.unknown_teams),
        }

    def update_ratings(self, home_team: str, away_team: str, home_score: int, away_score: int):
        """Update ratings after a game, weighted by margin of victory.

        A flat K treats a 2-point game and a 30-point blowout identically, which
        makes ratings lag badly on real form. ``elo.k_val`` scales the update by
        MOV and by how expected the result was, which is the standard treatment.
        """
        home_key = self._find_key(home_team) or home_team
        away_key = self._find_key(away_team) or away_team
        home_rating = self.get_rating(home_key)
        away_rating = self.get_rating(away_key)

        if home_score > away_score:
            actual_outcome = 1.0
        elif home_score < away_score:
            actual_outcome = 0.0
        else:
            actual_outcome = 0.5

        adjusted_home_rating = home_rating + self.home_advantage
        expected_outcome = self.calculate_win_probability(adjusted_home_rating, away_rating)

        margin = abs(home_score - away_score)
        k = elo_math.k_val(margin, away_rating - adjusted_home_rating)
        rating_change = k * (actual_outcome - expected_outcome)

        self.ratings[home_key] = home_rating + rating_change
        self.ratings[away_key] = away_rating - rating_change

        return {
            "home_new_rating": self.ratings[home_key],
            "away_new_rating": self.ratings[away_key],
            "rating_change": rating_change,
            "k_used": k,
            "season": self.season,
        }

    def regress_to_mean(self, factor: float = 0.25, league_mean: float = 1505.0):
        """Pull ratings toward the league mean, e.g. at a season boundary."""
        for team, rating in list(self.ratings.items()):
            self.ratings[team] = elo_math.new_season_elo(rating) if factor == 0.25 \
                else (1 - factor) * rating + factor * league_mean
        return self.ratings

    def initialize_team(self, team: str, rating: float = None):
        """Initialize or set a team's rating, replacing any alias of that team."""
        if rating is None:
            rating = self.default_rating
        existing = self._find_key(team)
        self.ratings[existing or team] = rating
    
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

    def save_ratings(self, filepath: str = "elo_ratings.json"):
        """Persist ratings, aliases resolved, with the season they belong to."""
        data = {
            "ratings": self.ratings,
            "last_updated": datetime.datetime.now().isoformat(),
            "season": self.season,
            "k_factor": self.k_factor,
            "home_advantage": self.home_advantage,
            "processed_game_ids": sorted(self.processed_game_ids),
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Elo ratings successfully saved to {filepath}")

    def load_ratings(self, filepath: str = "elo_ratings.json", regress_new_season: bool = True):
        """Load ratings, collapsing aliases and regressing across seasons.

        Carrying last season's ratings in at full strength makes the model
        overconfident on teams that changed roster over the summer. A partial
        regression toward the mean is the standard correction.
        """
        if not os.path.exists(filepath):
            print("No saved ratings found at this filepath")
            return False
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            raw = data.get("ratings", {})
            self.ratings = {}
            merged = 0
            for team, rating in raw.items():
                key = self._find_key(team)
                if key is not None and strategy.canonical_team(key) != strategy.canonical_team(team):
                    key = None
                if key is None:
                    for existing in self.ratings:
                        if strategy.canonical_team(existing) == strategy.canonical_team(team):
                            key = existing
                            break
                if key is not None and key in self.ratings:
                    self.ratings[key] = (self.ratings[key] + rating) / 2.0
                    merged += 1
                else:
                    self.ratings[key or team] = rating
            if merged:
                print(f"Merged {merged} duplicate team key(s) in saved ratings")

            self.k_factor = data.get("k_factor", self.k_factor)
            self.home_advantage = data.get("home_advantage", self.home_advantage)
            self.processed_game_ids = set(data.get("processed_game_ids", []))

            saved_season = data.get("season")
            if not saved_season:
                # Older saves have no season field; infer it from the timestamp.
                try:
                    stamp = datetime.datetime.fromisoformat(data["last_updated"])
                    saved_season = season_for(stamp.date())
                except (KeyError, TypeError, ValueError):
                    saved_season = None
            current = season_for(datetime.date.today())
            if regress_new_season and saved_season and saved_season != current:
                self.regress_to_mean()
                self.processed_game_ids = set()
                print(f"Season changed {saved_season} -> {current}: "
                      f"ratings regressed 25% toward the mean")
            self.season = current

            print(f"Loaded Elo Ratings (last updated: {data.get('last_updated', 'Unknown')})")
            return True
        except Exception as e:
            print(f"error: {e}")
            return False


class BettingAdvisor:
    """Main betting advisor class with AI analysis capabilities"""
    
    def __init__(self, bankroll: float = 1000.0, use_elo: bool = True):
        self.bankroll = bankroll
        self.bet_history = []
        self.use_elo = use_elo
        # A slate scan fetches every event in one API response. Keep those
        # prices so subsequent per-game analysis does not spend more quota.
        self._event_odds_cache: Dict[str, List[Bet]] = {}
        
        # Initialize Elo system
        if self.use_elo:
            self.elo = EloRatingSystem(k_factor=20, home_advantage=65)
            if not self.elo.load_ratings():
                self._initialize_default_ratings()
                self.elo.save_ratings()
            else:
                print("loading saved ratings")
    
    def _initialize_default_ratings(self):
        """Seed ratings for a cold start.

        These are a prior only: they are overwritten by real results as soon as
        games are processed. They are deliberately spread around the 1500 league
        mean rather than ranked by last season's finish, because a mis-specified
        prior is corrected by data while a confident wrong one is not.
        """
        nba_ratings = {
            "Boston Celtics": 1620,
            "Oklahoma City Thunder": 1615,
            "Denver Nuggets": 1585,
            "Cleveland Cavaliers": 1570,
            "New York Knicks": 1560,
            "Minnesota Timberwolves": 1550,
            "Indiana Pacers": 1540,
            "Los Angeles Lakers": 1535,
            "Golden State Warriors": 1530,
            "LA Clippers": 1525,
            "Milwaukee Bucks": 1520,
            "Houston Rockets": 1515,
            "Dallas Mavericks": 1510,
            "Philadelphia 76ers": 1505,
            "Sacramento Kings": 1500,
            "Phoenix Suns": 1495,
            "Miami Heat": 1490,
            "Orlando Magic": 1485,
            "New Orleans Pelicans": 1480,
            "Atlanta Hawks": 1475,
            "San Antonio Spurs": 1470,
            "Chicago Bulls": 1460,
            "Memphis Grizzlies": 1455,
            "Toronto Raptors": 1450,
            "Detroit Pistons": 1445,
            "Portland Trail Blazers": 1440,
            "Utah Jazz": 1430,
            "Brooklyn Nets": 1425,
            "Charlotte Hornets": 1420,
            "Washington Wizards": 1415,
        }
        # Clear aliases from older saves so a team cannot hold two ratings.
        self.elo.ratings = {}
        for team, rating in nba_ratings.items():
            self.elo.initialize_team(team, rating)

    @staticmethod
    def _mock_games() -> List[Game]:
        """Return NBA demonstration games when live odds are unavailable."""
        return [
            Game("basketball_nba", "Boston Celtics", "New York Knicks", "demo_001",
                 "2026-12-11T00:30:00Z"),
            Game("basketball_nba", "Denver Nuggets", "Los Angeles Lakers", "demo_002",
                 "2026-12-11T03:00:00Z"),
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
        """Fractional Kelly stake as a share of bankroll.

        Delegates to strategy.py so the caps are applied in exactly one place.
        The old version used a fixed 0.25 fraction with no cap, which could
        stake far more than the portfolio limits allow.
        """
        return strategy.kelly_fraction(win_prob, odds)

    def calculate_expected_value(self, win_prob: float, odds: float, stake: float = 1) -> float:
        """Expected value of a bet at decimal ``odds``."""
        return strategy.expected_value(win_prob, odds, stake)

    def no_vig_probabilities(self, odds) -> Dict[str, float]:
        """Fair, margin-free probabilities for a set of priced selections.

        Returns selection name -> probability, so the values sum to 1 per
        market instead of including the bookmaker's margin. Keys are the
        selection names exactly as passed in, so ``fair["Home"]`` works.
        Accepts ``Bet`` objects or ``strategy.Quote`` objects.
        """
        quotes = []
        for item in odds:
            quotes.append(item if isinstance(item, strategy.Quote) else item.as_quote())

        fair = strategy.fair_line(quotes)

        # Map canonical names back to the caller's spelling so lookups are
        # predictable even though matching is alias-tolerant.
        display = {}
        for q in quotes:
            if q.market != "totals" and q.selection:
                display.setdefault(strategy.canonical_team(q.selection), q.selection)

        flat: Dict[str, float] = {}
        for (market, _point), selections in fair.items():
            for label, prob in selections.items():
                key = display.get(label, label) if market != "totals" else label
                flat[key] = prob
        return flat

    def _parse_event_odds(self, event: Dict) -> List[Bet]:
        """Turn one Odds API event into the app's normalized quote objects."""
        bets: List[Bet] = []
        for bookmaker in event.get("bookmakers", []):
            book_name = bookmaker.get("title", bookmaker.get("key", "unknown"))
            for market in bookmaker.get("markets", []):
                key = market.get("key")
                for outcome in market.get("outcomes", []):
                    price = outcome.get("price")
                    if not price or price <= 1.0:
                        continue
                    point = outcome.get("point")
                    name = outcome.get("name", "")
                    if key == "h2h":
                        market_type = "Moneyline"
                    elif key == "spreads":
                        market_type = "Spread"
                    elif key == "totals":
                        market_type = "Total"
                    else:
                        continue
                    bets.append(Bet(
                        bet_type=market_type,
                        odds=float(price),
                        book=book_name,
                        implied_prob=self.decimal_to_implied_prob(float(price)),
                        market=key,
                        selection=name,
                        point=point,
                    ))
        return bets
    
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
                game = Game(
                    sport=sport,
                    home_team=event['home_team'],
                    away_team=event['away_team'],
                    game_id=event['id'],
                    commence_time=event['commence_time']
                )
                games.append(game)
                self._event_odds_cache[game.game_id] = self._parse_event_odds(event)
            
            print(f"Fetched {len(games)} games from The Odds API")
            print(f"Requests remaining: {response.headers.get('x-requests-remaining', 'Unknown')}")
            
            return games
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching from API: {e}")
            print("Falling back to mock data...\n")
            return self._mock_games()
    
    @staticmethod
    def parse_event(event: Dict) -> List[Bet]:
        """Turn one Odds API event into priced ``Bet`` objects.

        Shared by the single-game and whole-slate fetchers so the parsing rules
        (and therefore the candidate builder) can never diverge.
        """
        bets: List[Bet] = []
        for bookmaker in event.get("bookmakers", []):
            book_name = bookmaker.get("title", bookmaker.get("key", "unknown"))
            for market in bookmaker.get("markets", []):
                key = market.get("key")
                for outcome in market.get("outcomes", []):
                    price = outcome.get("price")
                    if not price or price <= 1.0:
                        continue
                    point = outcome.get("point")
                    name = outcome.get("name", "")
                    if key == "h2h":
                        market_type = "Moneyline"
                    elif key == "spreads":
                        market_type = "Spread"
                    elif key == "totals":
                        market_type = "Total"
                    else:
                        continue
                    bets.append(Bet(
                        bet_type=market_type,
                        odds=float(price),
                        book=book_name,
                        implied_prob=strategy.implied_prob(float(price)),
                        market=key,
                        selection=name,
                        point=point,
                    ))
        return bets

    def fetch_game_odds(self, game: Game, api_key: Optional[str] = None,
                        markets: str = "h2h,spreads,totals") -> List[Bet]:
        """Fetch every price for one game, across books and markets.

        Spreads and totals are kept, because moneyline-only analysis throws away
        the markets where a rating model is actually more accurate than the
        market. Returns an empty list when there is no key or the call fails.
        """
        api_key = api_key or os.environ.get("ODDS_API_KEY")
        if not api_key:
            return []

        url = f"https://api.the-odds-api.com/v4/sports/{game.sport}/odds"
        params = {
            "apiKey": api_key,
            "regions": "us",
            "markets": markets,
            "oddsFormat": "decimal",
            "eventIds": game.game_id,
        }
        try:
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
        except (requests.exceptions.RequestException, ValueError) as error:
            print(f"Could not fetch odds for {game.away_team} @ {game.home_team}: {error}")
            return []

        if not data:
            return []
        bets = self.parse_event(data[0])
        if bets:
            print(f"Fetched {len(bets)} prices from "
                  f"{len({b.book for b in bets})} books, {len({b.market for b in bets})} markets")
        return bets

    def fetch_slate(self, sport: str = "basketball_nba",
                    markets: str = "h2h,spreads",
                    api_key: Optional[str] = None,
                    regions: str = "us") -> List[Dict]:
        """Fetch every upcoming game and its prices in a single API call.

        The Odds API charges per request, not per event, so one call for the
        whole slate costs the same as one game. Returns a list of
        ``{"game": Game, "odds": [Bet]}`` dicts.
        """
        api_key = api_key or os.environ.get("ODDS_API_KEY")
        if not api_key:
            return []

        url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds"
        params = {
            "apiKey": api_key,
            "regions": regions,
            "markets": markets,
            "oddsFormat": "decimal",
        }
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()

        quota = {
            "remaining": response.headers.get("x-requests-remaining", "unknown"),
            "used": response.headers.get("x-requests-used", "unknown"),
        }
        slate = []
        for event in response.json():
            game = Game(
                sport=sport,
                home_team=event.get("home_team", ""),
                away_team=event.get("away_team", ""),
                game_id=event.get("id", ""),
                commence_time=event.get("commence_time"),
            )
            slate.append({"game": game, "odds": self.parse_event(event)})

        print(f"Fetched {len(slate)} games in one request "
              f"(API quota left: {quota['remaining']})")
        self.last_quota = quota
        return slate

    def get_mock_odds(self, game: Game, api_key: Optional[str] = None) -> List[Bet]:
        """Demo prices, clearly flagged so they can never be treated as real.

        The old version generated random prices around 1.8-2.2 for both sides,
        which produced a permanent fake edge and a permanent fake loss. Random
        prices are fine to exercise the UI, never to size a bet.
        """
        bets = self.fetch_game_odds(game, api_key)
        if bets:
            return bets

        import random
        rng = random.Random(f"{game.game_id}")
        books = ["DraftKings", "FanDuel", "BetMGM"]
        bets = []
        for book in books:
            home_price = round(rng.uniform(1.55, 2.35), 2)
            away_price = round(1 / (1 / home_price - 0.055) + rng.uniform(-0.05, 0.05), 2)
            bets.append(Bet(f"{game.away_team} ML", away_price, book,
                            self.decimal_to_implied_prob(away_price),
                            market="h2h", selection=game.away_team, is_mock=True))
            bets.append(Bet(f"{game.home_team} ML", home_price, book,
                            self.decimal_to_implied_prob(home_price),
                            market="h2h", selection=game.home_team, is_mock=True))
        return bets

    def build_candidates(self, game: Game, odds: List[Bet],
                         elo_prediction: Optional[Dict]) -> List["strategy.Candidate"]:
        """Compare the model to the de-vigged market and emit priced candidates.

        This is the only place probabilities come from. The LLM used to hand back
        ``estimated_win_prob`` values that went straight into Kelly, which meant
        a small local model was setting stake sizes.
        """
        if not elo_prediction:
            return []

        quotes = [b.as_quote() for b in odds]
        fair = strategy.fair_line(quotes)
        best = strategy.best_prices(quotes)
        # The grouping key stores abs(point), which is right for matching a
        # two-way market but wrong for pricing: the favourite's handicap is
        # negative. Keep each selection's own signed point.
        signed_point = {}
        for q in quotes:
            label = strategy.canonical_team(q.selection) if q.market != "totals" else q.selection
            if q.point is not None:
                signed_point[(q.market, round(abs(float(q.point)), 2), label)] = float(q.point)
        home, away = game.home_team, game.away_team
        proj_margin = elo_prediction["projected_margin"]
        candidates: List[strategy.Candidate] = []

        edge_note = ""
        if elo_prediction.get("unknown_teams"):
            edge_note = f"missing ratings for {', '.join(elo_prediction['unknown_teams'])}"

        for (market, point), selections in best.items():
            fair_probs = fair.get((market, point), {})
            if not fair_probs:
                continue

            for label, (price, book) in selections.items():
                if market == "h2h":
                    if strategy.same_team(label, home):
                        model_prob = elo_prediction["home_win_prob"]
                        readable = f"{home} ML"
                    elif strategy.same_team(label, away):
                        model_prob = elo_prediction["away_win_prob"]
                        readable = f"{away} ML"
                    else:
                        continue
                    fair_prob = fair_probs.get(strategy.canonical_team(label))
                    if fair_prob is None:
                        # Book used a different string for the same side.
                        match = next((p for k, p in fair_probs.items()
                                      if strategy.same_team(k, label)), None)
                        fair_prob = match
                    if fair_prob is None:
                        continue

                elif market == "spreads":
                    line = signed_point.get(
                        (market, point, strategy.canonical_team(label)), point or 0.0)
                    if strategy.same_team(label, home):
                        model_prob = strategy.margin_to_prob(proj_margin, line)
                        readable = f"{home} {line:+g}"
                        gap = abs(line + proj_margin)
                    elif strategy.same_team(label, away):
                        model_prob = strategy.margin_to_prob(-proj_margin, -line)
                        readable = f"{away} {line:+g}"
                        gap = abs(line - proj_margin)
                    else:
                        continue
                    fair_prob = next((p for k, p in fair_probs.items()
                                      if strategy.same_team(k, label)), None)
                    if fair_prob is None:
                        continue
                    # A live model should not disagree with a real line by a
                    # dozen points. When it does, the ratings are stale (new
                    # season, unprocessed games) and the "edge" is fictional.
                    if gap > strategy.MAX_PLAUSIBLE_MARGIN_GAP:
                        continue

                elif market == "totals":
                    # Elo says nothing about pace or total points, so no model
                    # probability is offered. Skipping is honest.
                    continue
                else:
                    continue

                candidates.append(strategy.Candidate(
                    market=market,
                    selection=readable,
                    price=price,
                    book=book,
                    model_prob=model_prob,
                    fair_prob=fair_prob,
                    point=point,
                    note=edge_note,
                ))
        return candidates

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
  "value_bets": [
    {{
      "team": "team name",
      "bet_type": "moneyline/spread/total",
      "estimated_win_prob": 0.XX (as decimal, e.g., 0.55 for 55%),
      "reasoning": "why this has value"
    }}
  ],
  "risk_factors": ["factor 1", "factor 2"],
  "confidence_level": "high/medium/low",
  "elo_vs_market": "brief comparison of Elo prediction vs market odds (if Elo data provided)"
}}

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
    
    def analyze_game(self, game: Game, verbose: bool = True) -> Dict:
        """Analyse one game and return sized, gated recommendations."""
        if verbose:
            print(f"\n{'='*60}")
            print(f"Analyzing: {game.away_team} @ {game.home_team}")
            print(f"{'='*60}\n")

        elo_prediction = None
        if self.use_elo:
            elo_prediction = self.elo.predict_game(game.home_team, game.away_team)
            if verbose:
                print("ELO RATING ANALYSIS:")
                print(f"  {game.home_team}: {elo_prediction['home_rating']:.0f}")
                print(f"  {game.away_team}: {elo_prediction['away_rating']:.0f}")
                print(f"  Rating Difference: {elo_prediction['rating_diff']:.0f} "
                      f"(home, after +{self.elo.home_advantage:g} advantage)")
                print(f"  Projected Margin: {game.home_team} "
                      f"{elo_prediction['projected_margin']:+.1f}")
                print(f"  Elo Win Probabilities:")
                print(f"    {game.home_team}: {elo_prediction['home_win_prob']*100:.1f}%")
                print(f"    {game.away_team}: {elo_prediction['away_win_prob']*100:.1f}%")
                if elo_prediction["unknown_teams"]:
                    print(f"  WARNING: no rating for {', '.join(elo_prediction['unknown_teams'])}; "
                          f"using the {self.elo.default_rating:.0f} default")
                print()

        odds = self.get_mock_odds(game)
        mock = any(b.is_mock for b in odds) or not odds

        candidates = self.build_candidates(game, odds, elo_prediction)
        sized = strategy.size_bets(candidates, self.bankroll)
        if mock:
            # Synthetic prices must never become a recommendation, no matter
            # how large the apparent edge is: the edge is an artefact.
            for bet in sized:
                bet.stake = 0.0
                if bet.rejected is None:
                    bet.rejected = "synthetic prices (demo mode)"
        recommendations = [b for b in sized if b.rejected is None]
        passed = [b for b in sized if b.rejected is not None]

        # The LLM is commentary now. It cannot set a probability or a stake.
        commentary = self.analyze_with_ai(game, odds, elo_prediction) if odds else {}

        result = {
            "game": game,
            "elo_prediction": elo_prediction,
            "analysis": commentary,
            "recommendations": recommendations,
            "passed": passed,
            "all_odds": odds,
            "mock_data": mock,
            "exposure": sum(b.stake for b in recommendations),
        }

        if verbose:
            self.print_analysis(result)
        return result

    def print_analysis(self, result: Dict):
        """Print the decision, including why bets were skipped."""
        analysis = result.get("analysis") or {}

        if result.get("mock_data"):
            print("!! DEMO MODE: no ODDS_API_KEY, so these prices are synthetic.")
            print("!! Probabilities are illustrative only. Do not bet from this output.\n")

        if analysis.get("matchup_analysis"):
            print("MATCHUP ANALYSIS:")
            print(f"  {analysis['matchup_analysis']}\n")
        if analysis.get("confidence_level"):
            print(f"COMMENTARY CONFIDENCE: {str(analysis['confidence_level']).upper()}\n")

        recs = result.get("recommendations", [])
        print(f"SIZED RECOMMENDATIONS ({len(recs)}):")
        if not recs:
            print("  none passed the edge and EV filters")
        for i, rec in enumerate(recs, 1):
            print(f"\n  {i}. {rec.selection}  [{rec.market}]")
            print(f"     Book: {rec.book} @ {rec.price:.2f}")
            print(f"     Fair market prob: {rec.fair_prob*100:.1f}%  "
                  f"Model prob: {rec.prob*100:.1f}%  Edge: {rec.edge*100:+.1f}%")
            print(f"     EV: ${rec.ev_per_unit*100:+.2f} per $100")
            print(f"     Stake: {rec.kelly_fraction*100:.2f}% of bankroll "
                  f"(${rec.stake:.2f})")

        passed = result.get("passed", [])
        if passed:
            print("\nFILTERED OUT:")
            for rec in passed:
                print(f"  - {rec.selection} @ {rec.price:.2f}: {rec.rejected} "
                      f"(edge {rec.edge*100:+.1f}%)")

        print(f"\nTotal exposure: ${result.get('exposure', 0):.2f} of "
              f"${self.bankroll:.2f} "
              f"({result.get('exposure', 0)/self.bankroll*100:.1f}% of bankroll)")

        for note in analysis.get("risk_factors", []):
            print(f"  RISK: {note}")
        print(f"\n{'='*60}\n")

    def compare_books(self, odds: List[Bet]) -> Dict[str, List[Bet]]:
        """Compare odds across different books"""
        by_book = {}
        for bet in odds:
            if bet.book not in by_book:
                by_book[bet.book] = []
            by_book[bet.book].append(bet)
        return by_book
    
    def calculate_arbitrage(self, odds: List[Bet]) -> List[Dict]:
        """Find genuine two-way arbitrage and the biggest line-shopping gains.

        Arbitrage means the sum of the best available implied probabilities is
        below 1, i.e. staking both sides returns a risk-free profit. The old
        check only compared a price to another price on the same selection,
        which is shopping value, not arbitrage.
        """
        quotes = [b.as_quote() for b in odds if not b.is_mock]
        best = strategy.best_prices(quotes)
        found: List[Dict] = []

        for (market, point), selections in best.items():
            if len(selections) != 2:
                continue
            (s1, (p1, b1)), (s2, (p2, b2)) = selections.items()
            implied = 1.0 / p1 + 1.0 / p2
            if implied < 1.0:
                profit = (1.0 / implied) - 1.0
                found.append({
                    "type": "arbitrage",
                    "market": market,
                    "point": point,
                    "legs": [(s1, p1, b1), (s2, p2, b2)],
                    "profit_pct": profit * 100,
                })
            else:
                fair = strategy.fair_line(quotes).get((market, point), {})
                for sel, (price, book) in selections.items():
                    fair_prob = next((v for k, v in fair.items()
                                      if strategy.same_team(k, sel) or k == sel), None)
                    if fair_prob is None:
                        continue
                    gain = fair_prob - strategy.implied_prob(price)
                    if gain > 0.01:
                        found.append({
                            "type": "line_shop",
                            "market": market,
                            "point": point,
                            "selection": sel,
                            "price": price,
                            "book": book,
                            "gain_pct": gain * 100,
                        })
        return sorted(found, key=lambda r: r.get("profit_pct", r.get("gain_pct", 0)),
                      reverse=True)


def log_recommendations(result: Dict) -> int:
    """Persist pre-game predictions so accuracy and CLV can be measured later."""
    game = result["game"]
    written = 0
    for rec in result.get("recommendations", []):
        ledger.log_bet({
            "game_id": game.game_id,
            "sport": game.sport,
            "home_team": game.home_team,
            "away_team": game.away_team,
            "market": rec.market,
            "selection": rec.selection,
            "point": rec.point,
            "price": rec.price,
            "book": rec.book,
            "prob": rec.prob,
            "fair_prob": rec.fair_prob,
            "stake": rec.stake,
            "mock": result.get("mock_data", False),
        })
        written += 1
    return written


def _ask(prompt: str, default: str = "") -> str:
    try:
        return input(prompt) or default
    except EOFError:
        return default


def main():
    """Main CLI interface"""
    print("=" * 60)
    print("AI-POWERED SPORTS BETTING ADVISOR")
    print("=" * 60)

    try:
        bankroll = float(_ask("\nEnter your bankroll ($): ", "1000") or "1000")
    except ValueError:
        bankroll = 1000.0
    use_elo = _ask("Use Elo rating system? (y/n): ", "y").lower() != "n"

    advisor = BettingAdvisor(bankroll=bankroll, use_elo=use_elo)

    print(f"\nBankroll set to: ${bankroll:.2f}")
    print(f"Elo ratings: {'Enabled' if use_elo else 'Disabled'} "
          f"({advisor.elo.season} season)")
    print(f"Staking: {strategy.KELLY_FRACTION:.0%} Kelly, "
          f"max {strategy.MAX_BET_FRACTION:.0%} per bet, "
          f"max {strategy.MAX_TOTAL_EXPOSURE:.0%} total, "
          f"min edge {strategy.MIN_EDGE:.0%}")

    if use_elo:
        if _ask("\nRefresh ratings from recent games? Uses API quota (y/n): ", "n").lower() == "y":
            advisor.elo.update_elo_from_recent(sport="basketball_nba", days_back=3)
        print("\nTop teams by Elo rating:")
        for i, (team, rating) in enumerate(advisor.elo.get_top_teams(5), 1):
            print(f"  {i}. {team}: {rating:.0f}")

    print("\nFetching games...")
    games = advisor.fetch_odds_api(sport="basketball_nba")

    if not games:
        print("No games returned.")
        return

    print(f"\nFound {len(games)} games:\n")
    for i, game in enumerate(games, 1):
        print(f"{i}. {game.away_team} @ {game.home_team}")

    try:
        choice = int(_ask("\nSelect game to analyze (number): ", "1")) - 1
    except ValueError:
        print("Invalid selection")
        return
    if not 0 <= choice < len(games):
        print("Invalid selection")
        return

    selected_game = games[choice]
    result = advisor.analyze_game(selected_game)

    if _ask("\nShow all odds from all books? (y/n): ", "n").lower() == "y":
        print("\nALL AVAILABLE ODDS:")
        for book, bets in advisor.compare_books(result["all_odds"]).items():
            print(f"\n{book}:")
            for bet in bets:
                print(f"  {bet.bet_type} {bet.selection} {bet.point if bet.point is not None else ''}"
                      f": {bet.odds:.2f} ({bet.implied_prob*100:.1f}%)"
                      f"{' [MOCK]' if bet.is_mock else ''}")

    signals = advisor.calculate_arbitrage(result["all_odds"])
    if signals:
        print("\nPRICE SIGNALS:")
        for sig in signals[:5]:
            if sig["type"] == "arbitrage":
                legs = " / ".join(f"{s} @ {p:.2f} ({b})" for s, p, b in sig["legs"])
                print(f"  ARBITRAGE {sig['market']}: {legs} -> {sig['profit_pct']:.2f}% risk-free")
            else:
                print(f"  Better than fair: {sig['selection']} @ {sig['price']:.2f} "
                      f"({sig['book']}) is {sig['gain_pct']:+.1f}% vs consensus")

    if result["recommendations"] and not result["mock_data"]:
        if _ask("\nLog these picks to bet_log.jsonl for tracking? (y/n): ", "y").lower() != "n":
            n = log_recommendations(result)
            print(f"Logged {n} pick(s). Run `python evaluate.py` after games settle.")
    elif result["recommendations"]:
        print("\nDemo picks are not logged: they came from synthetic prices.")

    if use_elo and _ask("\nUpdate Elo ratings with this game's result? (y/n): ", "n").lower() == "y":
        try:
            home_score = int(_ask(f"  {selected_game.home_team} final score: ", "0"))
            away_score = int(_ask(f"  {selected_game.away_team} final score: ", "0"))
        except ValueError:
            print("Scores must be integers.")
            return
        updated = advisor.elo.update_ratings(
            selected_game.home_team, selected_game.away_team, home_score, away_score)
        print("\nElo ratings updated!")
        print(f"  {selected_game.home_team}: {updated['home_new_rating']:.0f} "
              f"({updated['rating_change']:+.1f})")
        print(f"  {selected_game.away_team}: {updated['away_new_rating']:.0f} "
              f"({-updated['rating_change']:+.1f})")


if __name__ == "__main__":
    main()
