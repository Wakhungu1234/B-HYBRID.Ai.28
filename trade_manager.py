"""
Trade management helpers – risk, levels, outcome recording.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import logging
import math
from decimal import Decimal

from config import (
    SCALP_TP_ATR, SCALP_SL_ATR, SCALP_MIN_RR,
    RISK_PERCENT, MAX_HOLD_BARS_SCALP,
    USE_BREAK_EVEN, BE_TRIGGER_ATR, TRAIL_START_ATR, TRAIL_ATR_MULT
)
from feature_engine import FeatureVector

logger = logging.getLogger("trade_manager")


@dataclass
class TradeLevels:
    entry: float
    sl: float
    tp: float
    is_scalp: bool
    lots: float
    risk_reward: float


def compute_levels(
    direction: int,
    price: float,          # ask for buy, bid for sell
    atr: float,
    digits: int = 5,
    is_scalp: bool = True,
    structure_sl: Optional[float] = None,
    structure_tp: Optional[float] = None,
) -> Optional[TradeLevels]:
    if (direction == 0 or not math.isfinite(atr) or not math.isfinite(price)
            or atr <= 0 or price <= 0):
        return None

    sl_mult = SCALP_SL_ATR if is_scalp else 1.5
    tp_mult = SCALP_TP_ATR if is_scalp else 2.4

    sl_dist = atr * sl_mult
    tp_dist = atr * tp_mult
    if is_scalp and tp_dist < sl_dist * SCALP_MIN_RR:
        tp_dist = sl_dist * SCALP_MIN_RR

    if direction > 0:
        sl = price - sl_dist
        tp = price + tp_dist
        if structure_sl and structure_sl < price:
            # Prefer structure SL if tighter but still valid
            if price - structure_sl < sl_dist * 1.4:
                sl = structure_sl
        if structure_tp and structure_tp > price:
            tp = max(tp, structure_tp)
    else:
        sl = price + sl_dist
        tp = price - tp_dist
        if structure_sl and structure_sl > price:
            if structure_sl - price < sl_dist * 1.4:
                sl = structure_sl
        if structure_tp and structure_tp < price:
            tp = min(tp, structure_tp)

    # Round
    factor = 10 ** digits
    sl = round(sl * factor) / factor
    tp = round(tp * factor) / factor
    entry = round(price * factor) / factor

    if not (
        (direction > 0 and sl < entry < tp)
        or (direction < 0 and tp < entry < sl)
    ):
        return None

    rr = abs(tp - entry) / max(abs(entry - sl), 1e-8)
    return TradeLevels(
        entry=entry,
        sl=sl,
        tp=tp,
        is_scalp=is_scalp,
        lots=0.0,
        risk_reward=float(rr),
    )


def suggest_position_size(
    equity: float,
    entry: float,
    sl: float,
    risk_pct: float = RISK_PERCENT,
    tick_size: float = 0.0001,
    tick_value: float = 1.0,
    volume_min: float = 0.01,
    volume_max: float = 100.0,
    volume_step: float = 0.01,
) -> float:
    values = (equity, entry, sl, risk_pct, tick_size, tick_value,
              volume_min, volume_max, volume_step)
    if not all(math.isfinite(value) for value in values):
        return 0.0
    if (equity <= 0 or entry <= 0 or sl <= 0 or abs(entry - sl) < 1e-8
            or risk_pct <= 0 or tick_size <= 0 or tick_value <= 0
            or volume_min <= 0 or volume_max < volume_min or volume_step <= 0):
        return 0.0

    risk_money = equity * (risk_pct / 100.0)
    distance_ticks = abs(entry - sl) / tick_size
    raw_lots = risk_money / (distance_ticks * tick_value)
    if raw_lots < volume_min:
        return 0.0

    capped_lots = min(raw_lots, volume_max)
    steps = math.floor(
        (capped_lots - volume_min + volume_step * 1e-10) / volume_step
    )
    lots = volume_min + steps * volume_step
    precision = max(0, -Decimal(str(volume_step)).normalize().as_tuple().exponent)
    return round(lots, precision)


def should_be_scalp(fv: FeatureVector) -> bool:
    """Bias toward scalp when volatility is normal and MTF not strongly opposing."""
    if fv.volatility_regime > 1.8:
        return False
    if abs(fv.mtf_confluence) >= 0.9 and fv.local_direction != 0:
        # Strong higher-TF → allow swing
        if (fv.mtf_confluence > 0 and fv.local_direction > 0) or \
           (fv.mtf_confluence < 0 and fv.local_direction < 0):
            return False
    return True


def build_manage_advice(
    positions: List[Dict[str, Any]],
    bid: float,
    ask: float,
    atr: float,
) -> Dict[str, Any]:
    """Simple server-side management suggestions."""
    advice = {
        "close_all": False,
        "partial_close": False,
        "move_to_be": False,
        "tighten_trail": False,
        "reason": "ok",
        "actions": []
    }
    if not positions or atr <= 0:
        return advice

    for p in positions:
        typ = str(p.get("type", "BUY")).upper()
        open_price = float(p.get("open", 0))
        sl = float(p.get("sl", 0))
        profit = float(p.get("profit", 0))
        bars = int(p.get("bars", 0))
        ticket = p.get("ticket")

        # Scalp max hold
        if bars >= MAX_HOLD_BARS_SCALP:
            advice["actions"].append({"ticket": ticket, "action": "close", "reason": "max hold"})
            continue

        market_price = bid if typ == "BUY" else ask
        trailing_sl = (
            market_price - atr * TRAIL_ATR_MULT
            if typ == "BUY"
            else market_price + atr * TRAIL_ATR_MULT
        )
        improves_stop = (
            typ == "BUY" and market_price - open_price >= atr * TRAIL_START_ATR
            and (sl == 0 or trailing_sl > sl)
        ) or (
            typ == "SELL" and open_price - market_price >= atr * TRAIL_START_ATR
            and (sl == 0 or trailing_sl < sl)
        )
        if improves_stop:
            advice["tighten_trail"] = True
            advice["actions"].append({
                "ticket": ticket,
                "action": "trail",
                "sl": trailing_sl,
            })

        # Move to BE
        if (not improves_stop and USE_BREAK_EVEN and typ == "BUY"
                and bid - open_price >= atr * BE_TRIGGER_ATR):
            if sl < open_price:
                advice["move_to_be"] = True
                advice["actions"].append({"ticket": ticket, "action": "be"})
        if (not improves_stop and USE_BREAK_EVEN and typ == "SELL"
                and open_price - ask >= atr * BE_TRIGGER_ATR):
            if sl == 0 or sl > open_price:
                advice["move_to_be"] = True
                advice["actions"].append({"ticket": ticket, "action": "be"})

        # Partial on good profit
        if profit > 0 and abs(market_price - open_price) >= atr * 1.1:
            advice["partial_close"] = True
            advice["actions"].append({"ticket": ticket, "action": "partial_close"})

    if advice["actions"]:
        advice["reason"] = f"{len(advice['actions'])} actions"
    return advice