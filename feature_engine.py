"""
Feature extraction engine – SMC + Candlestick + Classic indicators
Produces a clean, consistent feature vector for the ML model and local scoring.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from collections import deque


@dataclass
class Candle:
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def range(self) -> float:
        return max(self.high - self.low, 1e-8)

    @property
    def upper_wick(self) -> float:
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> float:
        return min(self.open, self.close) - self.low

    @property
    def is_bull(self) -> bool:
        return self.close > self.open

    @property
    def is_bear(self) -> bool:
        return self.close < self.open


@dataclass
class SMCZone:
    kind: str               # "bull_ob", "bear_ob", "bull_fvg", "bear_fvg", "support", "resistance"
    top: float
    bottom: float
    start_time: int
    strength: float = 1.0
    inverted: bool = False


@dataclass
class StructurePoint:
    kind: str               # "HH", "HL", "LH", "LL", "SH", "SL"
    price: float
    time: int
    index: int


@dataclass
class FeatureVector:
    # Classic
    ema_fast: float = 0.0
    ema_mid: float = 0.0
    ema_slow: float = 0.0
    rsi: float = 50.0
    macd: float = 0.0
    macd_signal: float = 0.0
    macd_hist: float = 0.0
    atr: float = 0.0
    spread_points: float = 0.0

    # Trend / momentum
    ema_alignment: float = 0.0          # -1 .. +1
    rsi_momentum: float = 0.0           # normalized
    price_vs_ema_fast: float = 0.0

    # Candlestick
    pattern_bull_score: float = 0.0
    pattern_bear_score: float = 0.0
    pattern_strength: float = 0.0
    dominant_pattern: str = ""

    # SMC
    bos_direction: float = 0.0          # +1 bull BOS, -1 bear BOS
    choch_direction: float = 0.0
    liquidity_sweep: float = 0.0        # +1 bullish sweep, -1 bearish
    nearest_bull_ob_dist: float = 99.0  # ATR multiples
    nearest_bear_ob_dist: float = 99.0
    nearest_bull_fvg_dist: float = 99.0
    nearest_bear_fvg_dist: float = 99.0
    order_block_prox: float = 0.0
    fvg_prox: float = 0.0

    # Multi-TF
    mtf1_trend: float = 0.0
    mtf2_trend: float = 0.0
    mtf_confluence: float = 0.0

    # Regime
    volatility_regime: float = 1.0      # ATR / median ATR
    session_hour: float = 0.0

    # Meta
    local_direction: int = 0
    confidence_local: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_ml_array(self) -> np.ndarray:
        """Ordered numeric features for XGBoost / sklearn."""
        keys = [
            "ema_alignment", "rsi_momentum", "macd_hist", "price_vs_ema_fast",
            "pattern_bull_score", "pattern_bear_score", "pattern_strength",
            "bos_direction", "choch_direction", "liquidity_sweep",
            "nearest_bull_ob_dist", "nearest_bear_ob_dist",
            "nearest_bull_fvg_dist", "nearest_bear_fvg_dist",
            "order_block_prox", "fvg_prox",
            "mtf1_trend", "mtf2_trend", "mtf_confluence",
            "volatility_regime", "spread_points", "rsi", "atr"
        ]
        return np.array([getattr(self, k) for k in keys], dtype=np.float32)


class FeatureEngine:
    """
    Stateless feature builder. Call extract() with recent candles + indicator values.
    """

    def __init__(self, swing_strength: int = 3, lookback: int = 120):
        self.swing_strength = swing_strength
        self.lookback = lookback

    # ---------- helpers ----------
    def _ema(self, closes: np.ndarray, period: int) -> float:
        if len(closes) < period:
            return float(closes[-1]) if len(closes) else 0.0
        alpha = 2.0 / (period + 1)
        ema = closes[0]
        for c in closes[1:]:
            ema = alpha * c + (1 - alpha) * ema
        return float(ema)

    def _rsi(self, closes: np.ndarray, period: int = 14) -> float:
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes[-(period + 1):])
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_gain = np.mean(gains) + 1e-9
        avg_loss = np.mean(losses) + 1e-9
        rs = avg_gain / avg_loss
        return float(100 - (100 / (1 + rs)))

    def _atr(self, candles: List[Candle], period: int = 14) -> float:
        if len(candles) < 2:
            return 0.0
        trs = []
        for i in range(1, min(len(candles), period + 1)):
            c, p = candles[-i], candles[-i - 1] if i + 1 <= len(candles) else candles[-i]
            tr = max(c.high - c.low, abs(c.high - p.close), abs(c.low - p.close))
            trs.append(tr)
        return float(np.mean(trs)) if trs else 0.0

    def _macd(self, closes: np.ndarray) -> Tuple[float, float, float]:
        if len(closes) < 35:
            return 0.0, 0.0, 0.0
        ema12 = self._ema(closes, 12)
        ema26 = self._ema(closes, 26)
        macd = ema12 - ema26
        # crude signal
        signal = macd * 0.8
        hist = macd - signal
        return float(macd), float(signal), float(hist)

    # ---------- structure ----------
    def find_swings(self, candles: List[Candle]) -> List[StructurePoint]:
        pts: List[StructurePoint] = []
        n = len(candles)
        s = self.swing_strength
        if n < 2 * s + 3:
            return pts

        last_high = None
        last_low = None
        for i in range(s, n - s):
            is_sh = all(candles[i].high >= candles[i - k].high and candles[i].high >= candles[i + k].high
                        for k in range(1, s + 1))
            is_sl = all(candles[i].low <= candles[i - k].low and candles[i].low <= candles[i + k].low
                        for k in range(1, s + 1))
            if is_sh:
                tag = "SH"
                if last_high is not None:
                    tag = "HH" if candles[i].high > last_high else "LH"
                pts.append(StructurePoint(tag, candles[i].high, candles[i].time, i))
                last_high = candles[i].high
            if is_sl:
                tag = "SL"
                if last_low is not None:
                    tag = "HL" if candles[i].low > last_low else "LL"
                pts.append(StructurePoint(tag, candles[i].low, candles[i].time, i))
                last_low = candles[i].low
        return pts

    def detect_bos_choch(self, candles: List[Candle], swings: List[StructurePoint]) -> Tuple[float, float]:
        """Return (bos_dir, choch_dir). +1 bull, -1 bear."""
        if len(swings) < 4 or len(candles) < 5:
            return 0.0, 0.0

        highs = [p for p in swings if p.kind in ("HH", "LH", "SH")]
        lows = [p for p in swings if p.kind in ("HL", "LL", "SL")]
        if not highs or not lows:
            return 0.0, 0.0

        last_close = candles[-1].close
        bos = 0.0
        choch = 0.0

        # Simple recent BOS: close beyond last significant high/low
        recent_high = max(p.price for p in highs[-3:])
        recent_low = min(p.price for p in lows[-3:])

        if last_close > recent_high:
            bos = 1.0
        elif last_close < recent_low:
            bos = -1.0

        # CHoCH approximation: structure flip (HH then LL or HL then LH)
        if len(highs) >= 2 and len(lows) >= 2:
            if highs[-1].kind == "LH" and lows[-1].kind == "LL":
                choch = -1.0
            elif highs[-1].kind == "HH" and lows[-1].kind == "HL":
                choch = 1.0

        return bos, choch

    def detect_liquidity_sweep(self, candles: List[Candle], swings: List[StructurePoint]) -> float:
        if len(candles) < 4 or not swings:
            return 0.0
        last = candles[-1]
        prev = candles[-2]
        # Bullish sweep: take out recent low then close back above
        recent_lows = [p.price for p in swings if p.kind in ("LL", "HL", "SL")][-3:]
        recent_highs = [p.price for p in swings if p.kind in ("HH", "LH", "SH")][-3:]
        if recent_lows and last.low < min(recent_lows) and last.close > min(recent_lows):
            return 1.0
        if recent_highs and last.high > max(recent_highs) and last.close < max(recent_highs):
            return -1.0
        return 0.0

    def find_order_blocks(self, candles: List[Candle], atr: float) -> List[SMCZone]:
        zones: List[SMCZone] = []
        if atr <= 0 or len(candles) < 6:
            return zones
        look = min(60, len(candles) - 3)
        for i in range(2, look):
            c = candles[-i]
            prev = candles[-i - 1]
            # Bullish OB: last bearish candle before strong bullish move
            if prev.is_bear and c.is_bull and c.body > atr * 0.75 and c.close > prev.high:
                zones.append(SMCZone("bull_ob", prev.high, prev.low, prev.time, strength=1.2))
            if prev.is_bull and c.is_bear and c.body > atr * 0.75 and c.close < prev.low:
                zones.append(SMCZone("bear_ob", prev.high, prev.low, prev.time, strength=1.2))
        return sorted(zones, key=lambda zone: zone.start_time, reverse=True)[:8]

    def find_fvgs(self, candles: List[Candle]) -> List[SMCZone]:
        zones: List[SMCZone] = []
        if len(candles) < 5:
            return zones
        look = min(50, len(candles) - 2)
        for i in range(2, look):
            left = candles[-i - 1]
            mid = candles[-i]
            right = candles[-i + 1]
            # Bullish FVG
            if left.low > right.high:
                zones.append(SMCZone("bull_fvg", left.low, right.high, mid.time))
            # Bearish FVG
            if left.high < right.low:
                zones.append(SMCZone("bear_fvg", right.low, left.high, mid.time))
        return sorted(zones, key=lambda zone: zone.start_time, reverse=True)[:10]

    # ---------- candlestick patterns (core strong set) ----------
    def score_patterns(self, candles: List[Candle]) -> Tuple[float, float, float, str]:
        """Return bull_score, bear_score, strength, dominant_name."""
        if len(candles) < 5:
            return 0.0, 0.0, 0.0, ""

        bull = 0.0
        bear = 0.0
        names = []
        look = min(20, len(candles) - 3)

        for i in range(1, look):
            a = candles[-i]
            b = candles[-i - 1]
            c = candles[-i - 2] if i + 2 <= len(candles) else b
            body = max(a.body, 1e-8)
            rng = a.range
            weight = max(1.0, 12 - i)  # recency

            # Engulfing
            if b.is_bear and a.is_bull and a.open <= b.close and a.close >= b.open:
                bull += 3.0 * weight
                names.append("BullEng")
            if b.is_bull and a.is_bear and a.open >= b.close and a.close <= b.open:
                bear += 3.0 * weight
                names.append("BearEng")

            # Hammer / Shooting Star
            if a.lower_wick >= body * 2.0 and a.upper_wick <= body * 0.6 and a.close > a.low + rng * 0.6:
                if b.close < c.close:
                    bull += 2.2 * weight
                    names.append("Hammer")
            if a.upper_wick >= body * 2.0 and a.lower_wick <= body * 0.6 and a.close < a.high - rng * 0.6:
                if b.close > c.close:
                    bear += 2.2 * weight
                    names.append("SStar")

            # Morning / Evening star (simplified)
            if c.is_bear and b.body < rng * 0.3 and a.is_bull and a.close > (c.open + c.close) * 0.5:
                bull += 2.8 * weight
                names.append("MStar")
            if c.is_bull and b.body < rng * 0.3 and a.is_bear and a.close < (c.open + c.close) * 0.5:
                bear += 2.8 * weight
                names.append("EStar")

            # Tweezer
            tol = max(3e-5, rng * 0.12)
            if abs(a.low - b.low) <= tol and b.is_bear and a.is_bull:
                bull += 1.8 * weight
                names.append("TwBot")
            if abs(a.high - b.high) <= tol and b.is_bull and a.is_bear:
                bear += 1.8 * weight
                names.append("TwTop")

        strength = max(bull, bear)
        dominant = names[0] if names else ""
        return bull, bear, strength, dominant

    # ---------- main extract ----------
    def extract(
        self,
        candles: List[Candle],
        spread_points: float = 0.0,
        mtf1_trend: float = 0.0,
        mtf2_trend: float = 0.0,
        session_hour: float = 12.0,
        local_direction: int = 0,
    ) -> FeatureVector:
        fv = FeatureVector()
        if len(candles) < 10:
            return fv

        closes = np.array([c.close for c in candles], dtype=np.float64)
        atr = self._atr(candles)
        fv.atr = atr
        fv.spread_points = spread_points
        fv.session_hour = session_hour

        # Indicators
        fv.ema_fast = self._ema(closes, 8)
        fv.ema_mid = self._ema(closes, 20)
        fv.ema_slow = self._ema(closes, 50)
        fv.rsi = self._rsi(closes)
        macd, sig, hist = self._macd(closes)
        fv.macd = macd
        fv.macd_signal = sig
        fv.macd_hist = hist

        # Alignment
        if fv.ema_fast > fv.ema_mid > fv.ema_slow:
            fv.ema_alignment = 1.0
        elif fv.ema_fast < fv.ema_mid < fv.ema_slow:
            fv.ema_alignment = -1.0
        else:
            fv.ema_alignment = 0.0

        fv.rsi_momentum = (fv.rsi - 50.0) / 50.0
        last = candles[-1].close
        fv.price_vs_ema_fast = (last - fv.ema_fast) / max(atr, 1e-8)

        # Patterns
        bull, bear, strength, name = self.score_patterns(candles)
        fv.pattern_bull_score = bull
        fv.pattern_bear_score = bear
        fv.pattern_strength = strength
        fv.dominant_pattern = name

        # Structure
        swings = self.find_swings(candles[-self.lookback:])
        bos, choch = self.detect_bos_choch(candles, swings)
        fv.bos_direction = bos
        fv.choch_direction = choch
        fv.liquidity_sweep = self.detect_liquidity_sweep(candles, swings)

        # Zones
        obs = self.find_order_blocks(candles, atr)
        fvgs = self.find_fvgs(candles)

        def nearest_dist(zones: List[SMCZone], kind_prefix: str) -> float:
            best = 99.0
            for z in zones:
                if not z.kind.startswith(kind_prefix):
                    continue
                mid = (z.top + z.bottom) * 0.5
                d = abs(last - mid) / max(atr, 1e-8)
                if d < best:
                    best = d
            return best

        fv.nearest_bull_ob_dist = nearest_dist(obs, "bull_ob")
        fv.nearest_bear_ob_dist = nearest_dist(obs, "bear_ob")
        fv.nearest_bull_fvg_dist = nearest_dist(fvgs, "bull_fvg")
        fv.nearest_bear_fvg_dist = nearest_dist(fvgs, "bear_fvg")

        # Proximity scores (closer = higher positive for bullish zones when price is near)
        fv.order_block_prox = 0.0
        if fv.nearest_bull_ob_dist < 1.5:
            fv.order_block_prox += (1.5 - fv.nearest_bull_ob_dist) / 1.5
        if fv.nearest_bear_ob_dist < 1.5:
            fv.order_block_prox -= (1.5 - fv.nearest_bear_ob_dist) / 1.5

        fv.fvg_prox = 0.0
        if fv.nearest_bull_fvg_dist < 1.2:
            fv.fvg_prox += (1.2 - fv.nearest_bull_fvg_dist) / 1.2
        if fv.nearest_bear_fvg_dist < 1.2:
            fv.fvg_prox -= (1.2 - fv.nearest_bear_fvg_dist) / 1.2

        # MTF
        fv.mtf1_trend = float(mtf1_trend)
        fv.mtf2_trend = float(mtf2_trend)
        fv.mtf_confluence = 0.0
        if mtf1_trend == mtf2_trend and mtf1_trend != 0:
            fv.mtf_confluence = float(mtf1_trend)
        elif mtf1_trend != 0:
            fv.mtf_confluence = float(mtf1_trend) * 0.6

        # Volatility regime (simple)
        if len(candles) > 40:
            recent_atr = self._atr(candles[-20:])
            older_atr = self._atr(candles[-50:-20]) or recent_atr
            fv.volatility_regime = recent_atr / max(older_atr, 1e-8)
        else:
            fv.volatility_regime = 1.0

        fv.local_direction = local_direction

        # Local confidence heuristic
        score = 0.0
        if local_direction > 0:
            score += max(0, fv.ema_alignment) * 0.25
            score += max(0, fv.pattern_bull_score - fv.pattern_bear_score) * 0.02
            score += max(0, fv.bos_direction) * 0.2
            score += max(0, fv.liquidity_sweep) * 0.15
            score += max(0, fv.order_block_prox) * 0.15
            score += max(0, fv.mtf_confluence) * 0.15
        elif local_direction < 0:
            score += max(0, -fv.ema_alignment) * 0.25
            score += max(0, fv.pattern_bear_score - fv.pattern_bull_score) * 0.02
            score += max(0, -fv.bos_direction) * 0.2
            score += max(0, -fv.liquidity_sweep) * 0.15
            score += max(0, -fv.order_block_prox) * 0.15
            score += max(0, -fv.mtf_confluence) * 0.15

        fv.confidence_local = float(np.clip(score, 0.0, 0.95))
        return fv


def candles_from_payload(raw: List[Dict]) -> List[Candle]:
    """Convert EA JSON candles to Candle objects (oldest → newest)."""
    out = []
    for c in raw:
        out.append(Candle(
            time=int(c.get("time", 0)),
            open=float(c["open"]),
            high=float(c["high"]),
            low=float(c["low"]),
            close=float(c["close"]),
            volume=float(c.get("tick_volume", c.get("volume", 0))),
        ))
    # Ensure chronological (oldest first)
    if len(out) >= 2 and out[0].time > out[-1].time:
        out = list(reversed(out))
    return out