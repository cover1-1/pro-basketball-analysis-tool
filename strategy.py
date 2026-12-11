"""Decision math for the betting advisor.

Everything that decides *whether* and *how much* to bet lives here, so it can be
tested without network access. The three ideas that matter:

1. Never compare a true probability against a vigged price. De-vig the market
   first (``fair_line``), otherwise every bet looks like it has edge.
2. Shrink the model probability toward the fair market price (``blend``). A
   rating model that has never been backtested should not be trusted at full
   strength; shrinkage is the cheapest way to stop overbetting noise.
3. Size from the *shrunk* probability, cap each bet, and cap total exposure
   (``size_bets``). Per-bet fractional Kelly with no portfolio cap is how
   bankrolls die on a 12-game slate.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

# --------------------------------------------------------------------------
# Calibration constants. These are priors, not gospel: ``evaluate.py`` reports
# the numbers needed to fit them on your own results.
# --------------------------------------------------------------------------

# How much to trust the rating model vs the fair market price.
# 0.0 = ignore the model, 1.0 = trust it completely. 0.5 is deliberately modest.
MODEL_WEIGHT = 0.5

# Ignore anything below this edge (in probability points) after de-vigging.
MIN_EDGE = 0.02

# Fraction of full Kelly to stake.
KELLY_FRACTION = 0.25

# Hard cap on a single bet, as a share of bankroll. Tightened to 1%: at 3% a
# cold streak of 20 bets already costs half the bankroll.
MAX_BET_FRACTION = 0.01

# Hard cap on the sum of all open stakes, as a share of bankroll.
MAX_TOTAL_EXPOSURE = 0.10

# NBA: Elo points per point of scoring margin, and the standard deviation of a
# game's margin (both roughly league-wide). Used for the spread model.
ELO_PER_POINT = 25.0
MARGIN_SD = 12.0

# Point spread at which a model/line disagreement is treated as stale ratings
# rather than a real edge.
MAX_PLAUSIBLE_MARGIN_GAP = 12.0

_ALIASES = {
    "la clippers": "los angeles clippers",
    "l.a. clippers": "los angeles clippers",
    "los angeles clippers": "los angeles clippers",
    "la lakers": "los angeles lakers",
    "l.a. lakers": "los angeles lakers",
    "los angeles lakers": "los angeles lakers",
    "gs warriors": "golden state warriors",
    "golden state": "golden state warriors",
    "ny knicks": "new york knicks",
    "new york": "new york knicks",
    "no pelicans": "new orleans pelicans",
    "new orleans": "new orleans pelicans",
    "okc thunder": "oklahoma city thunder",
    "oklahoma city": "oklahoma city thunder",
    "philly 76ers": "philadelphia 76ers",
    "sixers": "philadelphia 76ers",
    "phoenix": "phoenix suns",
    "portland": "portland trail blazers",
    "sacramento": "sacramento kings",
    "san antonio": "san antonio spurs",
    "brooklyn": "brooklyn nets",
    "charlotte": "charlotte hornets",
    "cleveland": "cleveland cavaliers",
    "detroit": "detroit pistons",
    "houston": "houston rockets",
    "indiana": "indiana pacers",
    "memphis": "memphis grizzlies",
    "miami": "miami heat",
    "milwaukee": "milwaukee bucks",
    "minnesota": "minnesota timberwolves",
    "orlando": "orlando magic",
    "toronto": "toronto raptors",
    "utah": "utah jazz",
    "washington": "washington wizards",
    "atlanta": "atlanta hawks",
    "boston": "boston celtics",
    "chicago": "chicago bulls",
    "dallas": "dallas mavericks",
    "denver": "denver nuggets",
}


def canonical_team(name: str) -> str:
    """Collapse the naming variants that otherwise split a team's rating."""
    if not name:
        return ""
    key = re.sub(r"\s+", " ", name.strip().lower())
    key = key.replace(".", "")
    return _ALIASES.get(key, key)


def same_team(a: str, b: str) -> bool:
    """True when two strings refer to the same team, tolerating abbreviations."""
    ca, cb = canonical_team(a), canonical_team(b)
    if not ca or not cb:
        return False
    if ca == cb:
        return True
    # "lakers" vs "los angeles lakers": match on a distinctive trailing word.
    ta, tb = ca.split(), cb.split()
    if len(ta) == 1 and ta[0] in tb:
        return True
    if len(tb) == 1 and tb[0] in ta:
        return True
    return False


# --------------------------------------------------------------------------
# Pricing
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Quote:
    """One priced selection from one book."""

    market: str          # 'h2h', 'spreads', 'totals'
    selection: str       # team name, or 'Over' / 'Under'
    price: float         # decimal odds
    book: str
    point: Optional[float] = None


def devig(prices: Iterable[float]) -> Optional[List[float]]:
    """Multiplicative de-vig: strip the bookmaker margin from a full market.

    Returns fair probabilities in the same order, or None if a price is invalid.
    """
    prices = list(prices)
    if len(prices) < 2 or any(p <= 1.0 for p in prices):
        return None
    implied = [1.0 / p for p in prices]
    total = sum(implied)
    if total <= 0:
        return None
    return [p / total for p in implied]


def _group_key(q: Quote) -> Tuple[str, Optional[float]]:
    point = None if q.point is None else round(abs(float(q.point)), 2)
    return (q.market, point)


def fair_line(quotes: Iterable[Quote]) -> Dict[Tuple[str, Optional[float]], Dict[str, float]]:
    """Consensus fair probabilities per market/line, median across books.

    Only books that price every selection of the same market and line can be
    de-vigged, so partial books are skipped rather than silently skewing the
    consensus.
    """
    quotes = [q for q in quotes if q.price and q.price > 1.0]
    groups: Dict[Tuple[str, Optional[float]], Dict[str, List[Quote]]] = {}
    for q in quotes:
        groups.setdefault(_group_key(q), {}).setdefault(q.book, []).append(q)

    fair: Dict[Tuple[str, Optional[float]], Dict[str, float]] = {}
    for key, by_book in groups.items():
        n_selections = max(len(v) for v in by_book.values())
        if n_selections < 2:
            continue
        per_book: Dict[str, List[float]] = {}
        for book, book_quotes in by_book.items():
            names = {canonical_team(q.selection) if key[0] != "totals" else q.selection.lower()
                     for q in book_quotes}
            if len(names) != n_selections or len(book_quotes) != n_selections:
                continue
            probs = devig(q.price for q in book_quotes)
            if probs is None:
                continue
            for q, p in zip(book_quotes, probs):
                label = canonical_team(q.selection) if key[0] != "totals" else q.selection
                per_book.setdefault(label, []).append(p)
        if len(per_book) < n_selections:
            continue
        # Two or more books give a median consensus. A single book can still be
        # de-vigged, and a lone book is better than silently returning nothing.
        fair[key] = {sel: statistics.median(vals) for sel, vals in per_book.items()}
    return fair


def best_prices(quotes: Iterable[Quote]) -> Dict[Tuple[str, Optional[float]], Dict[str, Tuple[float, str]]]:
    """Best available price per selection, with the book offering it."""
    best: Dict[Tuple[str, Optional[float]], Dict[str, Tuple[float, str]]] = {}
    for q in quotes:
        if not q.price or q.price <= 1.0:
            continue
        label = canonical_team(q.selection) if q.market != "totals" else q.selection
        slot = best.setdefault(_group_key(q), {})
        current = slot.get(label)
        if current is None or q.price > current[0]:
            slot[label] = (q.price, q.book)
    return best


def implied_prob(price: float) -> float:
    return 1.0 / price if price and price > 1.0 else 0.0


def american_to_decimal(american: float) -> float:
    if american >= 100:
        return (american / 100.0) + 1.0
    return (100.0 / abs(american)) + 1.0


# --------------------------------------------------------------------------
# Probability and value
# --------------------------------------------------------------------------

def blend(model_prob: float, market_prob: float, weight: float = MODEL_WEIGHT) -> float:
    """Shrink the model toward the market. Bounds the damage from a bad model."""
    weight = max(0.0, min(1.0, weight))
    p = weight * model_prob + (1.0 - weight) * market_prob
    return max(0.001, min(0.999, p))


def expected_value(prob: float, price: float, stake: float = 1.0) -> float:
    """EV in currency for a stake at decimal ``price`` with win probability ``prob``."""
    return prob * stake * (price - 1.0) - (1.0 - prob) * stake


def edge(prob: float, fair_prob: float) -> float:
    return prob - fair_prob


def margin_to_prob(margin: float, line: float, sd: float = MARGIN_SD) -> float:
    """Probability the home side covers ``line`` given a projected margin.

    ``line`` is the home handicap (e.g. -5.5 means home must win by 6+).
    """
    threshold = -line
    return 0.5 * (1.0 + math.erf((margin - threshold) / (sd * math.sqrt(2.0))))


# --------------------------------------------------------------------------
# Staking
# --------------------------------------------------------------------------

@dataclass
class Candidate:
    """A bet the model likes, before sizing."""

    market: str
    selection: str
    price: float
    book: str
    model_prob: float
    fair_prob: float
    point: Optional[float] = None
    note: str = ""


@dataclass
class SizedBet:
    market: str
    selection: str
    price: float
    book: str
    point: Optional[float]
    prob: float
    fair_prob: float
    edge: float
    ev_per_unit: float
    kelly_fraction: float
    stake: float
    note: str
    rejected: Optional[str] = None

    @property
    def stake_pct(self) -> float:
        return self.kelly_fraction * 100.0


def kelly_fraction(prob: float, price: float, fraction: float = KELLY_FRACTION,
                   cap: float = MAX_BET_FRACTION) -> float:
    """Fractional Kelly as a share of bankroll, floored at zero and capped."""
    if price <= 1.0 or prob <= 0.0:
        return 0.0
    b = price - 1.0
    raw = (b * prob - (1.0 - prob)) / b
    if raw <= 0:
        return 0.0
    return min(raw * fraction, cap)


def size_bets(candidates: List[Candidate], bankroll: float,
              weight: float = MODEL_WEIGHT,
              min_edge: float = MIN_EDGE,
              fraction: float = KELLY_FRACTION,
              max_bet: float = MAX_BET_FRACTION,
              max_total: float = MAX_TOTAL_EXPOSURE) -> List[SizedBet]:
    """Turn candidates into stakes, rejecting anything that fails a gate.

    Every candidate comes back as a ``SizedBet`` so the caller can show *why*
    a bet was skipped, which matters more than the bets that were made.
    """
    sized: List[SizedBet] = []
    for c in candidates:
        p = blend(c.model_prob, c.fair_prob, weight)
        e = edge(p, c.fair_prob)
        ev = expected_value(p, c.price)
        kelly = kelly_fraction(p, c.price, fraction, max_bet)
        bet = SizedBet(
            market=c.market, selection=c.selection, price=c.price, book=c.book,
            point=c.point, prob=p, fair_prob=c.fair_prob, edge=e, ev_per_unit=ev,
            kelly_fraction=kelly, stake=bankroll * kelly, note=c.note,
        )
        if e < min_edge:
            bet.rejected = f"edge {e*100:+.1f}% below {min_edge*100:.0f}% minimum"
        elif ev <= 0:
            bet.rejected = "negative expected value at this price"
        elif kelly <= 0:
            bet.rejected = "Kelly says no bet"
        if bet.rejected is not None:
            # A rejected bet must never contribute exposure.
            bet.stake = 0.0
        sized.append(bet)

    live = [b for b in sized if b.rejected is None]
    committed = sum(b.stake for b in live)
    ceiling = bankroll * max_total
    if committed > ceiling and committed > 0:
        scale = ceiling / committed
        for b in live:
            b.stake *= scale
            b.kelly_fraction *= scale
    return sized


def settle_pnl(stake: float, price: float, won: bool) -> float:
    return stake * (price - 1.0) if won else -stake