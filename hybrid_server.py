"""
Hybrid ML + SMC Decision Server
FastAPI – local primary brain for the MT5 EA.
"""

from __future__ import annotations
import logging
import hmac
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator

from config import (
    API_KEY, SERVER_HOST, SERVER_PORT, MIN_CONFIDENCE, MAX_CANDLES,
    MIN_CANDLES, MAX_POSITIONS, MAX_SPREAD_POINTS, RISK_PERCENT,
    SESSION_TIMEZONE,
)
from feature_engine import FeatureEngine, candles_from_payload, FeatureVector
from ml_engine import MODEL_FEATURE_KEYS, ml_engine
from trade_manager import (
    compute_levels, should_be_scalp, build_manage_advice, suggest_position_size
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("hybrid_server")

app = FastAPI(title="Hybrid ML SMC Server", version="1.0.0")

engine = FeatureEngine(swing_strength=3, lookback=120)


# -------------------- Schemas --------------------
class CandleIn(BaseModel):
    time: int = Field(ge=0)
    open: float = Field(gt=0, allow_inf_nan=False)
    high: float = Field(gt=0, allow_inf_nan=False)
    low: float = Field(gt=0, allow_inf_nan=False)
    close: float = Field(gt=0, allow_inf_nan=False)
    tick_volume: float = Field(default=0, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_ohlc(self):
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("candle high must be at least open, close, and low")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("candle low must be at most open, close, and high")
        return self


class IndicatorsIn(BaseModel):
    ema20: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    ema50: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    rsi14: Optional[float] = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    macd: Optional[float] = Field(default=None, allow_inf_nan=False)
    macd_signal: Optional[float] = Field(default=None, allow_inf_nan=False)
    atr14: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)


class EASignalIn(BaseModel):
    direction: str = "NONE"
    bull_score: int = 0
    bear_score: int = 0
    pattern: str = ""

    @model_validator(mode="after")
    def validate_direction(self):
        self.direction = self.direction.upper()
        if self.direction not in {"BUY", "SELL", "NONE", "HOLD"}:
            raise ValueError("EA direction must be BUY, SELL, NONE, or HOLD")
        return self


class AnalyzeRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=32)
    timeframe: str = Field(default="M1", min_length=1, max_length=16)
    digits: int = Field(default=5, ge=0, le=10)
    point: float = Field(default=0.00001, gt=0, allow_inf_nan=False)
    bid: float = Field(gt=0, allow_inf_nan=False)
    ask: float = Field(gt=0, allow_inf_nan=False)
    candles: List[CandleIn] = Field(min_length=MIN_CANDLES, max_length=MAX_CANDLES)
    indicators: Optional[IndicatorsIn] = None
    ea_signal: Optional[EASignalIn] = None
    positions: List[Dict[str, Any]] = Field(max_length=500)
    max_positions: int = Field(default=MAX_POSITIONS, ge=1, le=100)
    max_spread_points: float = Field(
        default=MAX_SPREAD_POINTS, gt=0, allow_inf_nan=False
    )
    spread_points: Optional[float] = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    daily_loss_reached: bool
    mtf1_trend: int = Field(default=0, ge=-1, le=1)
    mtf2_trend: int = Field(default=0, ge=-1, le=1)
    equity: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    tick_size: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    tick_value: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    volume_min: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    volume_max: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    volume_step: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_market_data(self):
        if self.ask < self.bid:
            raise ValueError("ask must be greater than or equal to bid")
        volume_fields = (
            self.equity, self.tick_size, self.tick_value,
            self.volume_min, self.volume_max, self.volume_step,
        )
        supplied_volume_fields = [value is not None for value in volume_fields]
        if any(supplied_volume_fields) and not all(supplied_volume_fields):
            raise ValueError("all account and broker volume fields must be supplied together")
        if self.volume_min is not None and self.volume_max < self.volume_min:
            raise ValueError("volume_max must be greater than or equal to volume_min")
        times = [candle.time for candle in self.candles]
        if len(set(times)) != len(times):
            raise ValueError("candle timestamps must be unique")
        if times != sorted(times) and times != sorted(times, reverse=True):
            raise ValueError("candles must be ordered oldest-first or newest-first")
        return self


class AnalyzeResponse(BaseModel):
    direction: str
    candidate_direction: str = "HOLD"
    confidence: float
    sl: float = 0.0
    tp: float = 0.0
    entry: float = 0.0
    is_scalp: bool = True
    reason: str = ""
    decision_id: str = ""
    local_direction: int = 0
    features: Optional[Dict[str, Any]] = None
    lots: Optional[float] = None
    risk_reward: float = 0.0
    execution_ready: bool = False


class ManageRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=32)
    bid: float = Field(gt=0, allow_inf_nan=False)
    ask: float = Field(gt=0, allow_inf_nan=False)
    atr: float = Field(ge=0, allow_inf_nan=False)
    positions: List[Dict[str, Any]] = Field(max_length=500)

    @model_validator(mode="after")
    def validate_quotes(self):
        if self.ask < self.bid:
            raise ValueError("ask must be greater than or equal to bid")
        return self


class ManageResponse(BaseModel):
    close_all: bool = False
    partial_close: bool = False
    move_to_be: bool = False
    tighten_trail: bool = False
    reason: str = "ok"
    actions: List[Dict[str, Any]] = Field(default_factory=list)


class OutcomeRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=32)
    timeframe: str = Field(default="M1", min_length=1, max_length=16)
    direction: Literal[-1, 1]
    pnl: float = Field(allow_inf_nan=False)
    rr: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    features: Dict[str, Any] = Field(default_factory=dict)


# -------------------- Auth --------------------
def check_api_key(x_api_key: Optional[str]):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="Server API key is not configured")
    if not x_api_key or not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# -------------------- Routes --------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "time": datetime.now(timezone.utc).isoformat(),
        "timezone": SESSION_TIMEZONE,
        "api_key_configured": bool(API_KEY),
        "ml_ready": ml_engine.model_ready,
        "heuristic_ready": True,
        "decision_mode": ml_engine.decision_mode,
        "model_feature_count": len(MODEL_FEATURE_KEYS),
        "version": app.version,
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest, x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    t0 = time.perf_counter()

    positions = req.positions
    symbol_positions = sum(
        1 for position in positions
        if str(position.get("symbol", req.symbol)).upper() == req.symbol.upper()
    )
    position_limit = min(req.max_positions, MAX_POSITIONS)
    if symbol_positions >= position_limit:
        return AnalyzeResponse(
            direction="HOLD", confidence=0.0,
            reason="Maximum open positions reached",
            decision_id=str(uuid.uuid4()),
        )

    if req.daily_loss_reached:
        return AnalyzeResponse(
            direction="HOLD", confidence=0.0,
            reason="Daily loss limit reached", decision_id=str(uuid.uuid4())
        )

    effective_spread = max(
        (req.ask - req.bid) / req.point,
        req.spread_points or 0.0,
    )
    spread_limit = min(req.max_spread_points, MAX_SPREAD_POINTS)
    if effective_spread > spread_limit:
        return AnalyzeResponse(
            direction="HOLD", confidence=0.0,
            reason=f"Spread too high ({effective_spread:.1f})",
            decision_id=str(uuid.uuid4()),
        )

    # Parse candles
    raw = [candle.model_dump() for candle in req.candles]
    candles = candles_from_payload(raw)

    # Local direction from EA
    local_dir = 0
    if req.ea_signal:
        d = (req.ea_signal.direction or "").upper()
        if d == "BUY":
            local_dir = 1
        elif d == "SELL":
            local_dir = -1

    # Feature extraction
    fv: FeatureVector = engine.extract(
        candles=candles,
        spread_points=effective_spread,
        mtf1_trend=float(req.mtf1_trend),
        mtf2_trend=float(req.mtf2_trend),
        session_hour=float(datetime.now(timezone.utc).hour),
        local_direction=local_dir,
    )

    # Override some indicators if EA sent them
    if req.indicators:
        if req.indicators.rsi14 is not None:
            fv.rsi = req.indicators.rsi14
        if req.indicators.atr14 is not None and req.indicators.atr14 > 0:
            fv.atr = req.indicators.atr14
        if req.indicators.ema20 is not None:
            fv.ema_mid = req.indicators.ema20
        if req.indicators.ema50 is not None:
            fv.ema_slow = req.indicators.ema50

    # ML decision
    direction, confidence, reason = ml_engine.predict(fv)

    # Bias toward more active scalping when local signal agrees
    is_scalp = should_be_scalp(fv)
    if local_dir != 0 and direction == local_dir and confidence >= MIN_CONFIDENCE * 0.92:
        # Boost activity slightly for confluence
        confidence = min(0.96, confidence * 1.04)
        is_scalp = True

    decision_id = str(uuid.uuid4())[:12]
    candidate_direction = direction
    entry = req.ask if direction > 0 else req.bid
    sl = tp = lots = 0.0
    risk_reward = 0.0
    execution_ready = False

    if direction != 0 and fv.atr > 0:
        levels = compute_levels(
            direction=direction,
            price=entry,
            atr=fv.atr,
            digits=req.digits,
            is_scalp=is_scalp,
        )
        if levels:
            sl = levels.sl
            tp = levels.tp
            entry = levels.entry
            risk_reward = levels.risk_reward
            if all(value is not None for value in (
                req.equity, req.tick_size, req.tick_value,
                req.volume_min, req.volume_max, req.volume_step,
            )):
                lots = suggest_position_size(
                    equity=req.equity,
                    entry=entry,
                    sl=sl,
                    risk_pct=RISK_PERCENT,
                    tick_size=req.tick_size,
                    tick_value=req.tick_value,
                    volume_min=req.volume_min,
                    volume_max=req.volume_max,
                    volume_step=req.volume_step,
                )
                execution_ready = lots > 0
            if sl <= 0 or tp <= 0 or risk_reward <= 0:
                direction = 0
                reason = "Invalid stop-loss or take-profit levels"
                execution_ready = False
            elif not (
                (candidate_direction > 0 and sl < entry < tp)
                or (candidate_direction < 0 and tp < entry < sl)
            ):
                direction = 0
                reason = "Stop-loss or take-profit is on the wrong side of entry"
                execution_ready = False
            elif not execution_ready:
                reason = f"{reason} | risk sizing data missing or below broker minimum"
                direction = 0
        else:
            direction = 0
            reason = "Unable to calculate valid trade levels"
    elif direction != 0:
        direction = 0
        reason = "ATR unavailable; refusing signal without protective levels"

    dir_str = "BUY" if direction > 0 else ("SELL" if direction < 0 else "HOLD")
    candidate_dir_str = (
        "BUY" if candidate_direction > 0
        else ("SELL" if candidate_direction < 0 else "HOLD")
    )

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(
        "%s %s → %s conf=%.2f scalp=%s | %s | %.1fms",
        req.symbol, req.timeframe, dir_str, confidence, is_scalp, reason, elapsed
    )

    return AnalyzeResponse(
        direction=dir_str,
        candidate_direction=candidate_dir_str,
        confidence=round(confidence, 4),
        sl=sl,
        tp=tp,
        entry=entry,
        is_scalp=is_scalp,
        reason=reason,
        decision_id=decision_id,
        local_direction=local_dir,
        features=fv.to_dict(),
        lots=lots or None,
        risk_reward=risk_reward,
        execution_ready=execution_ready,
    )


@app.post("/api/manage", response_model=ManageResponse)
def manage(req: ManageRequest, x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    advice = build_manage_advice(req.positions, req.bid, req.ask, req.atr)
    return ManageResponse(**advice)


@app.post("/api/outcome")
def record_outcome(req: OutcomeRequest, x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    ml_engine.record_outcome(
        features=req.features,
        direction=req.direction,
        pnl=req.pnl,
        rr=req.rr,
        symbol=req.symbol,
        timeframe=req.timeframe,
    )
    return {"status": "recorded"}


@app.get("/api/weights")
def get_weights(x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    return {
        "weights": ml_engine.weights.weights,
        "n_updates": ml_engine.weights.n_updates
    }


if __name__ == "__main__":
    import uvicorn
    if not API_KEY:
        raise SystemExit(
            "Set HYBRID_API_KEY to a private value before starting the server."
        )
    logger.info("Starting Hybrid ML SMC Server on %s:%s", SERVER_HOST, SERVER_PORT)
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, log_level="info")