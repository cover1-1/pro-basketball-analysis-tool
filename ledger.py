"""Bet ledger and honest scoring.

Every recommendation gets written to ``bet_log.jsonl`` *before* the game, with
the model probability, the fair market probability and the price taken. That
record is the only way to answer "is this profitable?" later:

* Brier score and log loss: was the probability right, not just the winner?
* Calibration: when we said 58%, did it happen 58% of the time?
* CLV (closing line value): did the price we took beat the closing fair price?
  CLV is the fastest signal that a model has real edge.
* ROI: only meaningful on settled bets, so it is reported separately.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

LOG_PATH = "bet_log.jsonl"


def default_path() -> str:
    return os.environ.get("BET_LOG_PATH", LOG_PATH)


def _key(record: Dict) -> str:
    return "|".join(str(record.get(k, "")) for k in
                    ("game_id", "market", "selection", "point", "price"))


def log_bet(record: Dict, path: Optional[str] = None) -> Dict:
    """Append a pre-game prediction. Duplicate keys are ignored."""
    path = path or default_path()
    existing = {_key(r) for r in load(path)}
    entry = dict(record)
    entry.setdefault("logged_at", datetime.now(timezone.utc).isoformat())
    entry.setdefault("outcome", None)
    if _key(entry) in existing:
        return entry
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def load(path: Optional[str] = None) -> List[Dict]:
    path = path or default_path()
    if not os.path.exists(path):
        return []
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def save(records: Iterable[Dict], path: Optional[str] = None) -> None:
    """Rewrite the ledger atomically."""
    path = path or default_path()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, path)


def settle(records: List[Dict], winners: Dict[str, str]) -> int:
    """Fill in outcomes for records whose game has a known winner.

    ``winners`` maps game_id -> winning team name. Selection matching is
    delegated to strategy.same_team so abbreviations still settle.
    """
    from strategy import same_team

    filled = 0
    for r in records:
        if r.get("outcome") is not None:
            continue
        winner = winners.get(str(r.get("game_id")))
        if not winner:
            continue
        if r.get("market") == "totals":
            continue
        r["outcome"] = 1 if same_team(r.get("selection", ""), winner) else 0
        filled += 1
    return filled


def _scores(records: List[Dict], field: str) -> List[float]:
    out = []
    for r in records:
        p = r.get(field)
        if p is None or r.get("outcome") is None:
            continue
        p = min(max(float(p), 0.001), 0.999)
        y = int(r["outcome"])
        out.append((p, y))
    return out


def brier(pairs: List[tuple]) -> Optional[float]:
    if not pairs:
        return None
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def log_loss(pairs: List[tuple]) -> Optional[float]:
    if not pairs:
        return None
    total = 0.0
    for p, y in pairs:
        total -= y * math.log(p) + (1 - y) * math.log(1 - p)
    return total / len(pairs)


def calibration(pairs: List[tuple], bins: int = 5) -> List[Dict]:
    """Bucketed predicted vs actual frequency."""
    buckets = [{"lo": i / bins, "hi": (i + 1) / bins, "n": 0, "pred": 0.0,
                "hit": 0.0} for i in range(bins)]
    for p, y in pairs:
        idx = min(int(p * bins), bins - 1)
        b = buckets[idx]
        b["n"] += 1
        b["pred"] += p
        b["hit"] += y
    rows = []
    for b in buckets:
        if not b["n"]:
            continue
        rows.append({"range": f"{b['lo']*100:.0f}-{b['hi']*100:.0f}%", "n": b["n"],
                     "predicted": b["pred"] / b["n"], "actual": b["hit"] / b["n"],
                     "gap": b["hit"] / b["n"] - b["pred"] / b["n"]})
    return rows


def report(records: Optional[List[Dict]] = None, path: Optional[str] = None) -> Dict:
    records = records if records is not None else load(path)
    settled = [r for r in records if r.get("outcome") is not None]
    model_pairs = _scores(records, "prob")
    market_pairs = _scores(records, "fair_prob")

    staked = sum(float(r.get("stake") or 0) for r in settled)
    pnl = 0.0
    for r in settled:
        stake = float(r.get("stake") or 0)
        price = float(r.get("price") or 0)
        if stake and price > 1:
            pnl += stake * (price - 1) if r["outcome"] == 1 else -stake

    clv = [float(r["prob"]) - float(r["fair_close"])
           for r in records
           if r.get("fair_close") is not None and r.get("prob") is not None]

    return {
        "records": len(records),
        "settled": len(settled),
        "model_brier": brier(model_pairs),
        "market_brier": brier(market_pairs),
        "model_log_loss": log_loss(model_pairs),
        "market_log_loss": log_loss(market_pairs),
        "calibration": calibration(model_pairs),
        "staked": staked,
        "pnl": pnl,
        "roi": (pnl / staked) if staked else None,
        "mean_clv": (sum(clv) / len(clv)) if clv else None,
        "clv_samples": len(clv),
    }


def format_report(summary: Dict) -> str:
    def pct(v):
        return "n/a" if v is None else f"{v*100:.2f}%"

    lines = [
        f"Records: {summary['records']}  (settled: {summary['settled']})",
        f"Brier  model {summary['model_brier']:.4f}  vs  market {summary['market_brier']:.4f}"
        if summary["model_brier"] is not None and summary["market_brier"] is not None
        else "Brier: not enough settled bets yet",
        f"Log loss  model {summary['model_log_loss']:.4f}  vs  market {summary['market_log_loss']:.4f}"
        if summary["model_log_loss"] is not None else "Log loss: not enough settled bets yet",
        "",
        "Calibration:",
    ]
    if summary["calibration"]:
        lines.append(f"  {'bucket':>10} {'n':>5} {'predicted':>10} {'actual':>8} {'gap':>8}")
        for row in summary["calibration"]:
            lines.append(f"  {row['range']:>10} {row['n']:>5} "
                         f"{row['predicted']*100:>9.1f}% {row['actual']*100:>7.1f}% "
                         f"{row['gap']*100:>+7.1f}%")
    else:
        lines.append("  no settled bets yet")
    lines += [
        "",
        f"Staked: ${summary['staked']:.2f}   PnL: ${summary['pnl']:+.2f}   ROI: {pct(summary['roi'])}",
        f"Mean CLV: {pct(summary['mean_clv'])} over {summary['clv_samples']} bets"
        if summary["mean_clv"] is not None else "Mean CLV: need closing odds logged",
    ]
    return "\n".join(lines)
