The user can analyze upcoming NBA games using statistical models and sportsbooks' odds to evaluate expected value and optimal bet sizing. Game odds are fetched automatically and compared across multiple sportsbooks.

Built using Python, with statistical modeling and API integration for real-time data retrieval and persistent storage.

The goal of the project is to explore quantitative sports analytics and automate data-driven decision-making for professional basketball analysis.

## How a bet gets made

1. `analysis.py` projects a margin from Elo ratings (margin-of-victory weighted).
2. `strategy.py` de-vigs the market to a fair consensus price, then shrinks the
   model probability halfway toward that consensus.
3. A bet is only taken if the edge clears a floor and expected value is positive.
4. Stake = 25% Kelly, capped at 1% of bankroll per bet and 10% total.

The local LLM is commentary only. It never sets a probability or a stake.

Tunables live at the top of `strategy.py`: `MODEL_WEIGHT`, `MIN_EDGE`,
`KELLY_FRACTION`, `MAX_BET_FRACTION`, `MAX_TOTAL_EXPOSURE`.

## Setup

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # add your ODDS_API_KEY
python analysis.py