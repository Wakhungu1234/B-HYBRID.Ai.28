# Hybrid ML + SMC Trading System

Python decision server and the integration contract for an MT5 Expert Advisor.
The EA source is not currently present in this folder, so the HTTP API can be
tested here, but the complete MT5-to-server connection cannot yet be verified.

**Three cooperating layers**

1. **Local MT5 engine** – tick-driven pattern + indicator + basic SMC signals (fast, no network dependency).
2. **SMC / candlestick intelligence** – BOS/CHoCH approximation, liquidity sweeps, order-block & FVG proximity, multi-timeframe confluence.
3. **Adaptive ML engine** – weighted feature scoring + optional XGBoost, updated from closed-trade outcomes (not just an LLM API call).

## Important disclaimers

- No trading system can guarantee profits.
- An OpenAI / LLM API call is **not** a trained machine-learning trading model.
- This package implements a separate adaptive component that updates signal weights from historical outcomes.
- Always validate on demo / Strategy Tester first.
- Past performance (even after training) does not predict future results.
- Transaction costs, slippage and look-ahead bias must be respected in any serious evaluation.

## Project layout

```
HYBRID_ML_SMC_SYSTEM/
├── hybrid_server.py          # FastAPI decision server
├── ml_engine.py              # Adaptive scoring + optional XGBoost
├── feature_engine.py         # SMC + candle + indicator features
├── trade_manager.py          # Levels, risk helpers, manage advice
├── model_training.py         # Offline / periodic training from trade log
├── config.py                 # Central settings
├── requirements.txt
├── tests/                    # Focused API, risk, ML, and feature tests
└── README.md
```

## Quick start

### 1. Python server

```powershell
cd "C:\Users\BRIAN OMBATI\Desktop\HYBRID_ML_SMC_SYSTEM"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Use the same private value in the EA's API-key setting.
$env:HYBRID_API_KEY = "replace-with-a-long-random-local-secret"
python hybrid_server.py
```

The server listens on `http://0.0.0.0:8000` by default so it can accept
connections from outside the host. For local-only use, set
`HYBRID_SERVER_HOST=127.0.0.1`. `PORT` (used by many hosting platforms) takes
precedence over `HYBRID_SERVER_PORT`; the default port is 8000.

Health check: `GET /health`. Interactive API docs: `http://127.0.0.1:8000/docs`.
The health response reports XGBoost model readiness, heuristic readiness, and
whether the API key is configured. Without a model, decisions use the heuristic
score with the configured confidence threshold; `ml_ready` is false and
`decision_mode` is `heuristic`.

### Deploy with Docker

Build and run the included image, supplying a strong API key at runtime:

```powershell
docker build -t hybrid-ml-smc-server .
docker run --rm -p 8000:8000 `
  -e HYBRID_API_KEY="replace-with-a-long-random-secret" `
  -e PORT=8000 `
  hybrid-ml-smc-server
```

Configure the online host to build from the repository's `Dockerfile`, provide
`HYBRID_API_KEY` as a secret environment variable, and use its assigned `PORT`.
For persistence across container replacements, attach a writable persistent
volume and set `HYBRID_DATA_DIR`, `HYBRID_MODELS_DIR`, and/or
`HYBRID_LOGS_DIR` to paths on that volume. Without persistent storage, learned
weights and trade outcomes written inside the container may be lost on redeploy.
The host should terminate TLS and provide an HTTPS public URL; never send the
API key over public plain HTTP.

Run focused tests:

```powershell
python -m unittest discover -s tests -v
```

### API contract for the EA

The EA should send `POST https://<your-host>/api/analyze` (or
`http://127.0.0.1:8000/api/analyze` for local testing) with
`Content-Type: application/json`, an `X-API-Key` header, and a JSON body
containing symbol, timeframe, digits, point, bid/ask, at least 50 and at most
5,000 valid candles, EA direction, current symbol positions, and daily-loss
status. Candles may be oldest-first or newest-first, but must be consistently
ordered and have valid OHLC values.
Send account equity and broker tick/volume parameters (`equity`, `tick_size`,
`tick_value`, `volume_min`, `volume_max`, `volume_step`) for risk-based lot
sizing. These account and broker fields must be supplied together. Without
them, `candidate_direction` may show the analytical direction, but the
executable `direction` is `HOLD`, `execution_ready` is false, and `lots` is
null.

The response is JSON and includes executable direction, candidate direction,
score (`confidence`), entry, SL/TP, proposed lots, risk/reward,
`execution_ready`, and a `decision_id`. Treat the response as a suggestion,
not an order or guarantee; the EA should only use BUY/SELL when
`execution_ready` is true, validate the response and quotes, and fail closed
on timeouts, non-2xx responses, invalid JSON, or missing fields. Handle HTTP
401 (wrong/missing API key), 422 (invalid request), and 503 (server API key
not configured). The score is a rule/model score, not a calibrated probability
of profit. Session-hour features use UTC.

In MT5, add the host's exact HTTPS origin (for example
`https://your-service.example.com`) under **Tools → Options → Expert Advisors
→ Allow WebRequest for listed URL**. For local testing, allow
`http://127.0.0.1:8000`. Configure the EA to send the API key only in the
`X-API-Key` request header, never in the URL or logs. A hosted server cannot
reach an EA on a trader's local machine; the EA initiates outbound requests to
the server.

Other authenticated endpoints:

- `POST /api/manage`: send `symbol`, `bid`, `ask`, `atr`, and `positions`.
  Each position should include `ticket`, `type` (`BUY`/`SELL`), `open`, `sl`,
  `profit`, and `bars`. Apply returned `actions` only after independently
  validating the ticket and proposed stop/close operation.
- `POST /api/outcome`: after a trade closes, send `symbol`, `timeframe`,
  `direction` (`1` for BUY or `-1` for SELL), realized `pnl`, `rr`, and the
  `features` object saved from its analysis response. This supports adaptive
  weights; it does not place or modify orders.
- `GET /api/weights`: inspect current adaptive weights and update count.

All three require the same `X-API-Key` header. `/health` is public and intended
for host liveness checks; it does not indicate that a specific EA request or
trade is valid.

### 2. MetaTrader 5

The EA source is not included in this project folder. Once supplied, compile it
in MetaEditor, configure its API URL and API key to match `HYBRID_API_KEY`, and
test with a demo/paper account first. The EA must independently enforce broker
stop-distance rules, lot bounds, maximum positions, daily loss limits, and
fail-closed behavior on API errors/timeouts. This server returns analysis and
management suggestions; it does not submit orders to a broker.

## Server defaults

The backend defaults are a 0.62 decision-score threshold, 0.25% position-risk
input, four maximum same-symbol positions, 35 maximum spread points, and a 2%
daily-loss limit supplied by the EA. These are configuration values, not
validated trading recommendations. The EA source is absent, so its cooldown,
local-vs-server decision policy, and order-execution safeguards have not been
verified here.

## Architecture flow

```
MT5 ticks / candles
        │
        ▼
Local engine (patterns, EMA/RSI/MACD, BOS/sweep, MTF)
        │
        ├──► POST /api/analyze  ──► feature_engine + ml_engine
        │                                              │
        │                                              ▼
        │                                     direction + confidence + SL/TP
        │
        ▼
EA applies local/server rules and independent risk checks before any order
        │
        ▼
Trade management (BE, trail, max hold)
        │
        ▼
Closed trade → POST /api/outcome → adaptive weight update
```

## Training the model

After you have closed trades logged (server writes `data/trade_outcomes.csv`):

```bash
python model_training.py
```

This trains an XGBoost classifier on chronological data (no random shuffle),
including each trade's direction as an input feature, and saves
`models/xgb_signal_model.json`. Inference scores BUY and SELL separately. The
online heuristic-weight updater continues to run even without XGBoost.

## Design choices for activity + safety

- The EA should use a bounded request timeout and fail closed on network errors.
- The server returns analysis and does not submit broker orders.
- The server's `execution_ready` flag requires valid SL/TP levels and broker
  sizing data. The EA must still check broker stop distances and apply its own
  lot, position-count, spread, and daily-loss safeguards.
- Missing API keys and failed API responses must prevent the EA from treating
  the server response as an approval to trade.

## Next practical steps

1. Run the server tests and exercise the API with representative demo data.
2. Provide the EA source before claiming or validating an MT5 connection.
3. Use demo/Strategy Tester sessions before considering live trading.
4. Inspect the trade log and chronological validation results before retraining.

## License / use

Educational and research use. You are solely responsible for any live trading decisions and for complying with your broker’s and local regulations.
