import argparse
import json
import os
import sys
import time as time_module
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
SIGNALS_JSON = OUTPUT_DIR / "intraday_vwap_signals.json"
SIGNALS_CSV = OUTPUT_DIR / "intraday_vwap_signals.csv"
SNAPSHOT_JSON = OUTPUT_DIR / "intraday_vwap_snapshot.json"
SNAPSHOT_CSV = OUTPUT_DIR / "intraday_vwap_snapshot.csv"
ORDER_LOG = OUTPUT_DIR / "paper_orders.jsonl"
BACKTEST_RESULTS_JSONL = OUTPUT_DIR / "backtest_results.jsonl"
BACKTEST_SUMMARY_JSON = OUTPUT_DIR / "backtest_summary.json"

DEFAULT_SYMBOLS = ("TNA", "TQQQ", "SPY")
DEFAULT_BENCHMARK = "SPY"
DEFAULT_FEED = "iex"
DEFAULT_MIN_SCORE = 80.0
DEFAULT_MAX_SCORE = 95.0
DEFAULT_MIN_RR = 1.1
DEFAULT_LEVERAGE = 0.0
DEFAULT_INITIAL_EQUITY = 10_000.0
DEFAULT_NOTIONAL_PER_TRADE = 500.0
DEFAULT_MAX_ORDERS_PER_RUN = 3
DEFAULT_MAX_OPEN_POSITIONS = 5
DEFAULT_MAX_TOTAL_EXPOSURE = 2500.0
DEFAULT_INTERVAL_SECONDS = 300
DEFAULT_ORDER_TIME_IN_FORCE = "gtc"
DEFAULT_LIVE_TIMEOUT_MINUTES = 60
DEFAULT_EXIT_STRATEGY = "time_profit"
DEFAULT_PROFIT_EXIT_MINUTES = 15
DEFAULT_FORCE_CLOSE_TIME = "15:50"
DEFAULT_ENTRY_START_TIME = "09:35"
DEFAULT_ENTRY_END_TIME = "11:59"
DEFAULT_BLOCKED_MARKET_REGIMES = ""
DEFAULT_BLOCKED_VOLATILITY_REGIMES = "low_vol"
DEFAULT_BACKTEST_DEDUPE = "daily_symbol_direction"
DEFAULT_INSTRUMENT = "equity"
DEFAULT_OPTION_FEED = "indicative"
DEFAULT_OPTION_MIN_DTE = 7
DEFAULT_OPTION_MAX_DTE = 21
DEFAULT_OPTION_TARGET_DTE = 14
DEFAULT_OPTION_STRIKE_RANGE_PCT = 8.0
DEFAULT_OPTION_MAX_SPREAD_PCT = 20.0
DEFAULT_OPTION_MIN_OPEN_INTEREST = 0
DEFAULT_OPTION_MAX_PREMIUM = 0.0
DEFAULT_OPTION_MAX_CONTRACTS = 1
DEFAULT_OPTION_TAKE_PROFIT_PCT = 25.0
DEFAULT_OPTION_STOP_LOSS_PCT = 15.0
DEFAULT_OPTION_LIMIT_OFFSET_PCT = 2.0
DEFAULT_OPTION_CHAIN_LIMIT = 1000
DEFAULT_OPTION_QUOTE_LIMIT = 40
OPTION_CONTRACT_MULTIPLIER = 100
NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = timezone.utc


def load_local_env():
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def utc_now():
    return datetime.now(UTC_TZ)


def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        if isinstance(value, pd.Timestamp):
            value = value.to_pydatetime()
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def safe_float(value, default=np.nan):
    numeric = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric):
        return default
    return float(numeric)


def parse_symbols(raw_symbols, benchmark=DEFAULT_BENCHMARK):
    if not raw_symbols:
        symbols = list(DEFAULT_SYMBOLS)
    else:
        symbols = [item.strip().upper() for item in str(raw_symbols).split(",")]
    cleaned = []
    for symbol in symbols:
        if symbol and symbol not in cleaned:
            cleaned.append(symbol)
    benchmark = benchmark.upper()
    if benchmark and benchmark not in cleaned:
        cleaned.append(benchmark)
    return cleaned


def parse_csv_set(raw_value):
    if not raw_value:
        return set()
    return {
        item.strip().lower()
        for item in str(raw_value).split(",")
        if item.strip()
    }


def resolve_api_keys():
    load_local_env()
    api_key = (
        os.getenv("APCA_API_KEY_ID")
        or os.getenv("ALPACA_API_KEY_ID")
        or os.getenv("ALPACA_API_KEY")
    )
    secret_key = (
        os.getenv("APCA_API_SECRET_KEY")
        or os.getenv("ALPACA_API_SECRET_KEY")
        or os.getenv("ALPACA_SECRET_KEY")
    )
    if not api_key or not secret_key:
        raise RuntimeError(
            "Alpaca credentials missing. Fill local_vwap_bot/.env or set "
            "APCA_API_KEY_ID and APCA_API_SECRET_KEY."
        )
    return api_key, secret_key


def import_alpaca_data():
    try:
        from alpaca.data.enums import DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
    except ImportError as exc:
        raise RuntimeError("alpaca-py missing. Run `python3 -m pip install -r requirements.txt`.") from exc
    return DataFeed, StockHistoricalDataClient, StockBarsRequest, TimeFrame


def import_alpaca_trading():
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.enums import (
            ContractType,
            OrderClass,
            OrderSide,
            PositionIntent,
            QueryOrderStatus,
            TimeInForce,
        )
        from alpaca.trading.requests import (
            GetOrdersRequest,
            GetOptionContractsRequest,
            LimitOrderRequest,
            MarketOrderRequest,
            StopLossRequest,
            TakeProfitRequest,
        )
    except ImportError as exc:
        raise RuntimeError("alpaca-py missing. Run `python3 -m pip install -r requirements.txt`.") from exc
    return {
        "TradingClient": TradingClient,
        "ContractType": ContractType,
        "OrderClass": OrderClass,
        "OrderSide": OrderSide,
        "PositionIntent": PositionIntent,
        "QueryOrderStatus": QueryOrderStatus,
        "TimeInForce": TimeInForce,
        "GetOrdersRequest": GetOrdersRequest,
        "GetOptionContractsRequest": GetOptionContractsRequest,
        "LimitOrderRequest": LimitOrderRequest,
        "MarketOrderRequest": MarketOrderRequest,
        "StopLossRequest": StopLossRequest,
        "TakeProfitRequest": TakeProfitRequest,
    }


def import_alpaca_options_data():
    try:
        from alpaca.data.enums import OptionsFeed
        from alpaca.data.historical import OptionHistoricalDataClient
        from alpaca.data.requests import OptionLatestQuoteRequest
    except ImportError as exc:
        raise RuntimeError("alpaca-py missing. Run `python3 -m pip install -r requirements.txt`.") from exc
    return OptionsFeed, OptionHistoricalDataClient, OptionLatestQuoteRequest


def resolve_feed(feed_name, data_feed_enum):
    normalized = str(feed_name or DEFAULT_FEED).strip().lower()
    feed_map = {
        "iex": getattr(data_feed_enum, "IEX", None),
        "sip": getattr(data_feed_enum, "SIP", None),
        "delayed_sip": getattr(data_feed_enum, "DELAYED_SIP", None),
        "delayed-sip": getattr(data_feed_enum, "DELAYED_SIP", None),
    }
    resolved = feed_map.get(normalized)
    if resolved is None:
        valid = ", ".join(sorted(key for key, value in feed_map.items() if value is not None))
        raise ValueError(f"Unsupported Alpaca feed '{feed_name}'. Valid feeds: {valid}.")
    return resolved, normalized.replace("-", "_")


def resolve_option_feed(feed_name, option_feed_enum):
    normalized = str(feed_name or DEFAULT_OPTION_FEED).strip().lower()
    feed_map = {
        "indicative": getattr(option_feed_enum, "INDICATIVE", None),
        "opra": getattr(option_feed_enum, "OPRA", None),
    }
    resolved = feed_map.get(normalized)
    if resolved is None:
        valid = ", ".join(sorted(key for key, value in feed_map.items() if value is not None))
        raise ValueError(f"Unsupported Alpaca option feed '{feed_name}'. Valid feeds: {valid}.")
    return resolved, normalized


def previous_weekday(value):
    while value.weekday() >= 5:
        value -= timedelta(days=1)
    return value


def default_session_date():
    ny_now = utc_now().astimezone(NY_TZ)
    if ny_now.weekday() >= 5:
        return previous_weekday(ny_now.date())
    if ny_now.time() < time(9, 30):
        return previous_weekday(ny_now.date() - timedelta(days=1))
    return ny_now.date()


def parse_session_date(value):
    if not value:
        return default_session_date()
    return datetime.strptime(value, "%Y-%m-%d").date()


def session_bounds(session_date):
    start = datetime.combine(session_date, time(9, 30), tzinfo=NY_TZ)
    end = datetime.combine(session_date, time(16, 0), tzinfo=NY_TZ)
    return start.astimezone(UTC_TZ), end.astimezone(UTC_TZ)


def current_session_window(session_date):
    start, end = session_bounds(session_date)
    now = utc_now()
    if start <= now <= end:
        end = now
    return start, end


def is_regular_intraday_window(now=None):
    now = now or utc_now()
    ny_now = now.astimezone(NY_TZ)
    return ny_now.weekday() < 5 and time(9, 35) <= ny_now.time() <= time(15, 45)


def parse_hhmm(value):
    hour, minute = str(value).split(":", 1)
    return time(int(hour), int(minute))


def is_after_force_close_time(args, now=None):
    now = now or utc_now()
    return now.astimezone(NY_TZ).time() >= parse_hhmm(args.force_close_time)


def is_entry_time_window(args, now=None):
    now = now or utc_now()
    ny_time = now.astimezone(NY_TZ).time()
    return parse_hhmm(args.entry_start_time) <= ny_time <= parse_hhmm(args.entry_end_time)


def fetch_alpaca_bars(symbols, start, end, feed_name):
    api_key, secret_key = resolve_api_keys()
    DataFeed, StockHistoricalDataClient, StockBarsRequest, TimeFrame = import_alpaca_data()
    feed, normalized_feed = resolve_feed(feed_name, DataFeed)
    client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
        feed=feed,
    )
    bars = client.get_stock_bars(request).df
    if bars is None or bars.empty:
        return pd.DataFrame(), normalized_feed
    bars = bars.reset_index()
    if "symbol" not in bars.columns:
        bars["symbol"] = symbols[0]
    bars["symbol"] = bars["symbol"].astype(str).str.upper()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    return bars, normalized_feed


def enrich_vwap_bars(bars, benchmark=DEFAULT_BENCHMARK):
    if bars.empty:
        return bars
    required = {"symbol", "timestamp", "open", "high", "low", "close", "volume"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"Alpaca bars missing columns: {', '.join(sorted(missing))}")

    df = bars.copy().sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[df["volume"] > 0].copy()
    if df.empty:
        return df

    grouped = df.groupby("symbol", group_keys=False)
    df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3.0
    df["bar_dollar_volume"] = df["typical_price"] * df["volume"]
    df["cum_dollar_volume"] = grouped["bar_dollar_volume"].cumsum()
    df["cum_volume"] = grouped["volume"].cumsum()
    df["vwap"] = df["cum_dollar_volume"] / df["cum_volume"].replace(0, np.nan)
    df["minute_index"] = grouped.cumcount() + 1
    df["first_open"] = grouped["open"].transform("first")
    df["session_return_pct"] = ((df["close"] / df["first_open"]) - 1.0) * 100.0
    df["bar_return"] = grouped["close"].pct_change().fillna(0.0)

    expanding_vol = grouped["bar_return"].transform(
        lambda series: series.expanding(min_periods=10).std()
    )
    df["intraday_realized_vol_pct"] = (
        expanding_vol * np.sqrt(df["minute_index"].clip(lower=1)) * 100.0
    ).replace([np.inf, -np.inf], np.nan)
    df["intraday_realized_vol_pct"] = df["intraday_realized_vol_pct"].fillna(0.35).clip(lower=0.10)
    df["vwap_distance_pct"] = ((df["close"] - df["vwap"]) / df["vwap"]) * 100.0
    df["vwap_distance_z"] = df["vwap_distance_pct"] / df["intraday_realized_vol_pct"]
    df["vwap_slope_15m_pct"] = grouped["vwap"].pct_change(15).fillna(0.0) * 100.0

    rolling_median_volume = grouped["volume"].transform(
        lambda series: series.shift(1).rolling(20, min_periods=5).median()
    )
    fallback_volume = grouped["volume"].transform(lambda series: series.expanding(min_periods=2).median())
    expected_volume = rolling_median_volume.fillna(fallback_volume).replace(0, np.nan)
    df["volume_ratio_20m"] = (df["volume"] / expected_volume).replace([np.inf, -np.inf], np.nan)
    df["volume_ratio_20m"] = df["volume_ratio_20m"].fillna(1.0).clip(lower=0.01)

    benchmark_symbol = benchmark.upper()
    benchmark_frame = (
        df[df["symbol"] == benchmark_symbol][["timestamp", "session_return_pct", "close"]]
        .rename(columns={"session_return_pct": "benchmark_return_pct", "close": "benchmark_close"})
        .drop_duplicates("timestamp")
    )
    if benchmark_frame.empty:
        df["benchmark_return_pct"] = 0.0
        df["benchmark_close"] = np.nan
    else:
        df = df.merge(benchmark_frame, on="timestamp", how="left")
        df["benchmark_return_pct"] = df["benchmark_return_pct"].ffill().fillna(0.0)
    df["residual_return_pct"] = df["session_return_pct"] - df["benchmark_return_pct"]
    return df


def latest_snapshot(enriched_bars, benchmark=DEFAULT_BENCHMARK):
    if enriched_bars.empty:
        return pd.DataFrame()
    snapshot = (
        enriched_bars.sort_values(["symbol", "timestamp"])
        .groupby("symbol", as_index=False)
        .tail(1)
        .copy()
    )
    snapshot["benchmark"] = benchmark.upper()
    return snapshot.sort_values("residual_return_pct", ascending=False).reset_index(drop=True)


def rr_ratio(entry, target, invalidation):
    risk = abs(entry - invalidation)
    reward = abs(target - entry)
    if risk <= 0:
        return np.nan
    return round(float(reward / risk), 2)


def bounded_score(value):
    return float(np.clip(value, 0.0, 100.0))


def format_rationale(row, setup_type, direction):
    if setup_type == "mean_reversion":
        side = "under" if direction == "long" else "over"
        return (
            f"VWAP reversion: price {side} VWAP, z={row['vwap_distance_z']:.2f}, "
            f"residual={row['residual_return_pct']:.2f}%, vol_ratio={row['volume_ratio_20m']:.2f}."
        )
    side = "over" if direction == "long" else "under"
    return (
        f"VWAP continuation: price {side} VWAP, slope15={row['vwap_slope_15m_pct']:.2f}%, "
        f"residual={row['residual_return_pct']:.2f}%, vol_ratio={row['volume_ratio_20m']:.2f}."
    )


def build_signal(row, setup_type, direction, session_date, feed_name, generated_at):
    entry = safe_float(row["close"])
    vwap = safe_float(row["vwap"])
    sigma_pct = max(safe_float(row["intraday_realized_vol_pct"], 0.35), 0.10) / 100.0
    stop_pct = max(0.003, min(0.012, 0.55 * sigma_pct))

    if setup_type == "mean_reversion":
        target = vwap
        invalidation = entry * (1.0 - stop_pct) if direction == "long" else entry * (1.0 + stop_pct)
        score = (
            min(abs(row["vwap_distance_z"]) / 2.4, 1.0) * 36.0
            + max(0.0, 1.0 - abs(row["residual_return_pct"]) / 1.2) * 20.0
            + max(0.0, 1.0 - max(row["volume_ratio_20m"] - 1.0, 0.0) / 2.0) * 18.0
            + min(row["cum_dollar_volume"] / 20_000_000.0, 1.0) * 16.0
            + (10.0 if 20 <= row["minute_index"] <= 360 else 4.0)
        )
    else:
        risk_reference = max(abs(entry - vwap), entry * stop_pct)
        invalidation = entry - risk_reference if direction == "long" else entry + risk_reference
        target = entry + 1.8 * risk_reference if direction == "long" else entry - 1.8 * risk_reference
        score = (
            max(0.0, 1.0 - abs(abs(row["vwap_distance_z"]) - 0.65) / 1.0) * 22.0
            + min(abs(row["residual_return_pct"]) / 1.5, 1.0) * 24.0
            + min(max(row["volume_ratio_20m"] - 1.0, 0.0) / 1.5, 1.0) * 20.0
            + min(abs(row["vwap_slope_15m_pct"]) / 0.25, 1.0) * 14.0
            + min(row["cum_dollar_volume"] / 20_000_000.0, 1.0) * 12.0
            + (8.0 if 20 <= row["minute_index"] <= 360 else 3.0)
        )

    return {
        "generated_at": generated_at.isoformat(),
        "session_date": session_date.isoformat(),
        "signal_type": setup_type,
        "direction": direction,
        "ticker": row["symbol"],
        "timestamp": row["timestamp"].isoformat(),
        "last_price": round(entry, 4),
        "vwap": round(vwap, 4),
        "target_price": round(target, 4),
        "invalidation_price": round(invalidation, 4),
        "risk_reward": rr_ratio(entry, target, invalidation),
        "setup_score": round(bounded_score(score), 2),
        "vwap_distance_pct": round(safe_float(row["vwap_distance_pct"]), 4),
        "vwap_distance_z": round(safe_float(row["vwap_distance_z"]), 3),
        "session_return_pct": round(safe_float(row["session_return_pct"]), 3),
        "benchmark_return_pct": round(safe_float(row["benchmark_return_pct"]), 3),
        "residual_return_pct": round(safe_float(row["residual_return_pct"]), 3),
        "volume_ratio_20m": round(safe_float(row["volume_ratio_20m"]), 3),
        "vwap_slope_15m_pct": round(safe_float(row["vwap_slope_15m_pct"]), 4),
        "cumulative_volume": int(row["cum_volume"]),
        "cumulative_dollar_volume": round(safe_float(row["cum_dollar_volume"]), 2),
        "data_feed": feed_name,
        "rationale": format_rationale(row, setup_type, direction),
    }


def generate_vwap_signals(snapshot, session_date, feed_name, benchmark=DEFAULT_BENCHMARK):
    if snapshot.empty:
        return []
    generated_at = utc_now()
    signals = []
    benchmark_symbol = benchmark.upper()
    for _, row in snapshot.iterrows():
        if row["symbol"] == benchmark_symbol or row["minute_index"] < 20:
            continue
        z = safe_float(row["vwap_distance_z"])
        residual = safe_float(row["residual_return_pct"])
        volume_ratio = safe_float(row["volume_ratio_20m"], 1.0)
        vwap_slope = safe_float(row["vwap_slope_15m_pct"], 0.0)
        above_vwap = row["close"] > row["vwap"]
        below_vwap = row["close"] < row["vwap"]

        if z <= -1.2 and residual > -0.75 and volume_ratio < 2.5:
            signals.append(build_signal(row, "mean_reversion", "long", session_date, feed_name, generated_at))
        if z >= 1.2 and residual < 0.75 and volume_ratio < 2.5:
            signals.append(build_signal(row, "mean_reversion", "short", session_date, feed_name, generated_at))
        if above_vwap and 0.15 <= z <= 1.25 and residual >= 0.45 and volume_ratio >= 1.25 and vwap_slope > 0:
            signals.append(build_signal(row, "flow_continuation", "long", session_date, feed_name, generated_at))
        if below_vwap and -1.25 <= z <= -0.15 and residual <= -0.45 and volume_ratio >= 1.25 and vwap_slope < 0:
            signals.append(build_signal(row, "flow_continuation", "short", session_date, feed_name, generated_at))

    signals = [signal for signal in signals if signal["risk_reward"] and signal["risk_reward"] >= 1.0]
    signals.sort(key=lambda item: item["setup_score"], reverse=True)
    return signals


def write_signal_outputs(signals, snapshot):
    ensure_output_dir()
    pd.DataFrame(signals).to_csv(SIGNALS_CSV, index=False)
    SIGNALS_JSON.write_text(json.dumps(json_safe(signals), indent=2), encoding="utf-8")
    columns = [
        "symbol",
        "timestamp",
        "close",
        "vwap",
        "vwap_distance_pct",
        "vwap_distance_z",
        "session_return_pct",
        "benchmark_return_pct",
        "residual_return_pct",
        "volume_ratio_20m",
        "vwap_slope_15m_pct",
        "cum_volume",
        "cum_dollar_volume",
        "minute_index",
    ]
    snapshot_output = snapshot[[column for column in columns if column in snapshot.columns]].copy()
    snapshot_output.to_csv(SNAPSHOT_CSV, index=False)
    SNAPSHOT_JSON.write_text(
        json.dumps(json_safe(snapshot_output.to_dict(orient="records")), indent=2),
        encoding="utf-8",
    )


def fetch_current_signals(args, session_date=None):
    benchmark = args.benchmark.strip().upper()
    symbols = parse_symbols(args.symbols, benchmark=benchmark)
    session_date = session_date or parse_session_date(args.date)
    start, end = current_session_window(session_date)
    bars, feed_name = fetch_alpaca_bars(symbols, start, end, args.feed)
    if bars.empty:
        raise RuntimeError(f"No Alpaca minute bars returned for {session_date.isoformat()} via {args.feed}.")
    enriched = enrich_vwap_bars(bars, benchmark=benchmark)
    snapshot = latest_snapshot(enriched, benchmark=benchmark)
    regime = classify_market_regime(enriched, benchmark=benchmark)
    signals = generate_vwap_signals(snapshot, session_date, feed_name, benchmark=benchmark)
    signals = [
        signal
        for signal in signals
        if signal["setup_score"] >= args.min_score and signal["risk_reward"] >= args.min_rr
        and signal_passes_execution_filters(signal, args, regime=regime)
    ][: args.signal_limit]
    for signal in signals:
        signal["regime"] = regime
    write_signal_outputs(signals, snapshot)
    return signals, snapshot, session_date, feed_name


def iter_session_dates(start_date, end_date):
    current = start_date
    while current <= end_date:
        if current.weekday() < 5:
            yield current
        current += timedelta(days=1)


def iter_backtest_timestamps(session_date, entry_start_time=DEFAULT_ENTRY_START_TIME, entry_end_time=DEFAULT_ENTRY_END_TIME):
    current = datetime.combine(session_date, parse_hhmm(entry_start_time), tzinfo=NY_TZ)
    end = datetime.combine(session_date, parse_hhmm(entry_end_time), tzinfo=NY_TZ)
    while current <= end:
        yield current.astimezone(UTC_TZ)
        current += timedelta(minutes=5)


def check_outcome(
    signal,
    bars_after,
    timeout_minutes=60,
    exit_strategy=DEFAULT_EXIT_STRATEGY,
    profit_exit_minutes=DEFAULT_PROFIT_EXIT_MINUTES,
):
    entry = float(signal["last_price"])
    target = float(signal["target_price"])
    stop = float(signal["invalidation_price"])
    direction = signal["direction"]
    max_bars = max(1, int(timeout_minutes))
    relevant_bars = bars_after.sort_values("timestamp").head(max_bars)
    exit_strategy = str(exit_strategy or DEFAULT_EXIT_STRATEGY).lower()
    profit_exit_minutes = max(1, int(profit_exit_minutes))

    for index, (_, bar) in enumerate(relevant_bars.iterrows(), start=1):
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])

        if direction == "long":
            stop_hit = low <= stop
            target_hit = exit_strategy == "fixed_target" and high >= target
            if stop_hit and target_hit:
                exit_price = stop
                result = "stop"
            elif target_hit:
                exit_price = target
                result = "target"
            elif stop_hit:
                exit_price = stop
                result = "stop"
            elif exit_strategy == "time_profit" and index >= profit_exit_minutes and close > entry:
                exit_price = close
                result = "time_profit"
            else:
                continue
            pnl_pct = ((exit_price / entry) - 1.0) * 100.0
            return {"result": result, "bars_to_close": index, "pnl_pct": round(pnl_pct, 4)}

        stop_hit = high >= stop
        target_hit = exit_strategy == "fixed_target" and low <= target
        if stop_hit and target_hit:
            exit_price = stop
            result = "stop"
        elif target_hit:
            exit_price = target
            result = "target"
        elif stop_hit:
            exit_price = stop
            result = "stop"
        elif exit_strategy == "time_profit" and index >= profit_exit_minutes and close < entry:
            exit_price = close
            result = "time_profit"
        else:
            continue
        pnl_pct = ((entry - exit_price) / entry) * 100.0
        return {"result": result, "bars_to_close": index, "pnl_pct": round(pnl_pct, 4)}

    if relevant_bars.empty:
        exit_price = entry
        bars_to_close = 0
    else:
        exit_price = float(relevant_bars.iloc[-1]["close"])
        bars_to_close = len(relevant_bars)
    if direction == "long":
        pnl_pct = ((exit_price / entry) - 1.0) * 100.0
    else:
        pnl_pct = ((entry - exit_price) / entry) * 100.0
    return {"result": "timeout", "bars_to_close": bars_to_close, "pnl_pct": round(pnl_pct, 4)}


def backtest_signal_key(signal, dedupe_mode):
    if dedupe_mode == "daily_symbol_direction":
        return (
            signal["session_date"],
            signal["ticker"],
            signal["direction"],
        )
    if dedupe_mode == "daily_symbol_setup_direction":
        return (
            signal["session_date"],
            signal["ticker"],
            signal["direction"],
            signal["signal_type"],
        )
    return (
        signal["session_date"],
        signal["ticker"],
        signal["direction"],
        signal["signal_type"],
        signal["timestamp"],
    )


def rr_achieved(signal, pnl_pct):
    entry = float(signal["last_price"])
    stop = float(signal["invalidation_price"])
    risk_pct = abs((entry - stop) / entry) * 100.0
    if risk_pct <= 0:
        return np.nan
    return float(pnl_pct) / risk_pct


def classify_market_regime(enriched_bars, benchmark=DEFAULT_BENCHMARK):
    benchmark_symbol = benchmark.upper()
    benchmark_rows = enriched_bars[enriched_bars["symbol"] == benchmark_symbol]
    if benchmark_rows.empty:
        return {
            "market_regime": "unknown",
            "volatility_regime": "unknown",
            "combined_regime": "unknown",
            "benchmark": benchmark_symbol,
        }

    row = benchmark_rows.sort_values("timestamp").iloc[-1]
    session_return = safe_float(row.get("session_return_pct"), 0.0)
    vwap_distance = safe_float(row.get("vwap_distance_pct"), 0.0)
    vwap_slope = safe_float(row.get("vwap_slope_15m_pct"), 0.0)
    realized_vol = safe_float(row.get("intraday_realized_vol_pct"), 0.0)
    volume_ratio = safe_float(row.get("volume_ratio_20m"), 1.0)

    if session_return >= 0.25 and vwap_distance >= 0.0 and vwap_slope >= 0.0:
        market_regime = "bull_trend"
    elif session_return <= -0.25 and vwap_distance <= 0.0 and vwap_slope <= 0.0:
        market_regime = "bear_trend"
    elif vwap_distance >= 0.0 and vwap_slope >= 0.0:
        market_regime = "bullish_vwap"
    elif vwap_distance <= 0.0 and vwap_slope <= 0.0:
        market_regime = "bearish_vwap"
    else:
        market_regime = "neutral_chop"

    if realized_vol >= 0.80 or volume_ratio >= 2.0:
        volatility_regime = "high_vol"
    elif realized_vol <= 0.25 and volume_ratio <= 0.8:
        volatility_regime = "low_vol"
    else:
        volatility_regime = "normal_vol"

    return {
        "market_regime": market_regime,
        "volatility_regime": volatility_regime,
        "combined_regime": f"{market_regime}_{volatility_regime}",
        "benchmark": benchmark_symbol,
        "benchmark_return_pct": round(session_return, 4),
        "benchmark_vwap_distance_pct": round(vwap_distance, 4),
        "benchmark_vwap_slope_15m_pct": round(vwap_slope, 4),
        "benchmark_intraday_realized_vol_pct": round(realized_vol, 4),
        "benchmark_volume_ratio_20m": round(volume_ratio, 4),
    }


def signal_passes_execution_filters(signal, args, regime=None):
    if signal["setup_score"] > args.max_score:
        return False

    regime = regime or {}
    blocked_market_regimes = parse_csv_set(args.blocked_market_regimes)
    blocked_volatility_regimes = parse_csv_set(args.blocked_volatility_regimes)
    market_regime = str(regime.get("market_regime", "")).lower()
    volatility_regime = str(regime.get("volatility_regime", "")).lower()

    if market_regime and market_regime in blocked_market_regimes:
        return False
    if volatility_regime and volatility_regime in blocked_volatility_regimes:
        return False
    return True


def build_backtest_equity_curve(records, initial_equity, leverage=0.0, notional_per_trade=DEFAULT_NOTIONAL_PER_TRADE):
    initial_equity = float(initial_equity)
    if initial_equity <= 0:
        raise ValueError("--initial-equity must be positive.")
    exposure_fraction = float(leverage) if leverage > 0 else float(notional_per_trade) / initial_equity
    equity = initial_equity
    peak_equity = initial_equity
    max_drawdown_pct = 0.0
    max_drawdown_amount = 0.0
    account_returns = []
    equity_points = []
    losing_streak = 0
    max_losing_streak = 0

    sorted_records = sorted(
        records,
        key=lambda record: (
            record.get("evaluated_at", ""),
            record.get("signal", {}).get("ticker", ""),
        ),
    )
    for index, record in enumerate(sorted_records, start=1):
        trade_return_pct = safe_float(record.get("outcome", {}).get("pnl_pct"), 0.0)
        account_return_pct = trade_return_pct * exposure_fraction
        pnl_amount = equity * (account_return_pct / 100.0)
        equity += pnl_amount
        peak_equity = max(peak_equity, equity)
        drawdown_amount = peak_equity - equity
        drawdown_pct = (drawdown_amount / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        max_drawdown_amount = max(max_drawdown_amount, drawdown_amount)
        max_drawdown_pct = max(max_drawdown_pct, drawdown_pct)
        account_returns.append(account_return_pct)
        if account_return_pct < 0:
            losing_streak += 1
            max_losing_streak = max(max_losing_streak, losing_streak)
        elif account_return_pct > 0:
            losing_streak = 0
        equity_points.append(
            {
                "trade": index,
                "evaluated_at": record.get("evaluated_at"),
                "ticker": record.get("signal", {}).get("ticker"),
                "trade_return_pct": round(trade_return_pct, 4),
                "account_return_pct": round(account_return_pct, 4),
                "equity": round(equity, 2),
                "drawdown_pct": round(drawdown_pct, 4),
            }
        )

    total_return_pct = ((equity / initial_equity) - 1.0) * 100.0
    wins = [value for value in account_returns if value > 0]
    losses = [value for value in account_returns if value < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    return {
        "initial_equity": round(initial_equity, 2),
        "final_equity": round(equity, 2),
        "total_return_pct": round(total_return_pct, 4),
        "leverage": round(float(leverage), 4),
        "exposure_fraction": round(exposure_fraction, 4),
        "profit_factor_account": round(gross_profit / gross_loss, 4)
        if gross_loss
        else (None if gross_profit else 0.0),
        "expectancy_account_pct": round(float(np.mean(account_returns)), 4)
        if account_returns
        else 0.0,
        "median_account_return_pct": round(float(np.median(account_returns)), 4)
        if account_returns
        else 0.0,
        "best_account_trade_pct": round(max(account_returns), 4) if account_returns else 0.0,
        "worst_account_trade_pct": round(min(account_returns), 4) if account_returns else 0.0,
        "max_drawdown_pct": round(max_drawdown_pct, 4),
        "max_drawdown_amount": round(max_drawdown_amount, 2),
        "max_losing_streak": max_losing_streak,
        "closed_trade_curve_points": equity_points,
    }


def summarize_backtest(records, args=None):
    total_signals = len(records)
    wins = [record for record in records if record["outcome"]["pnl_pct"] > 0]
    losses = [record for record in records if record["outcome"]["pnl_pct"] < 0]
    gross_profit = sum(record["outcome"]["pnl_pct"] for record in wins)
    gross_loss = abs(sum(record["outcome"]["pnl_pct"] for record in losses))
    rr_values = [record["rr_achieved"] for record in records if not pd.isna(record["rr_achieved"])]

    summary = {
        "generated_at": utc_now().isoformat(),
        "total_signals": total_signals,
        "win_rate": round((len(wins) / total_signals) * 100.0, 2) if total_signals else 0.0,
        "average_rr_achieved": round(float(np.mean(rr_values)), 4) if rr_values else 0.0,
        "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss else (None if gross_profit else 0.0),
        "expectancy_per_trade": round(
            float(np.mean([record["outcome"]["pnl_pct"] for record in records])), 4
        )
        if records
        else 0.0,
        "per_symbol": {},
        "per_setup": {},
        "per_direction": {},
        "per_score_bucket": {},
        "per_regime": {},
        "per_volatility_regime": {},
        "per_combined_regime": {},
    }
    if args is not None:
        summary["account_curve"] = build_backtest_equity_curve(
            records,
            initial_equity=args.initial_equity,
            leverage=args.leverage,
            notional_per_trade=args.notional_per_trade,
        )

    def group_stats(group_records):
        group_wins = [record for record in group_records if record["outcome"]["pnl_pct"] > 0]
        group_losses = [record for record in group_records if record["outcome"]["pnl_pct"] < 0]
        group_gross_profit = sum(record["outcome"]["pnl_pct"] for record in group_wins)
        group_gross_loss = abs(sum(record["outcome"]["pnl_pct"] for record in group_losses))
        group_rr = [
            record["rr_achieved"] for record in group_records if not pd.isna(record["rr_achieved"])
        ]
        return {
            "signals": len(group_records),
            "win_rate": round((len(group_wins) / len(group_records)) * 100.0, 2),
            "average_rr_achieved": round(float(np.mean(group_rr)), 4) if group_rr else 0.0,
            "profit_factor": round(group_gross_profit / group_gross_loss, 4)
            if group_gross_loss
            else (None if group_gross_profit else 0.0),
            "expectancy_per_trade": round(
                float(np.mean([record["outcome"]["pnl_pct"] for record in group_records])), 4
            ),
        }

    for symbol in sorted({record["signal"]["ticker"] for record in records}):
        summary["per_symbol"][symbol] = group_stats(
            [record for record in records if record["signal"]["ticker"] == symbol]
        )
    for setup in sorted({record["signal"]["signal_type"] for record in records}):
        summary["per_setup"][setup] = group_stats(
            [record for record in records if record["signal"]["signal_type"] == setup]
        )
    for direction in sorted({record["signal"]["direction"] for record in records}):
        summary["per_direction"][direction] = group_stats(
            [record for record in records if record["signal"]["direction"] == direction]
        )
    for bucket in sorted({int(record["signal"]["setup_score"] // 10 * 10) for record in records}):
        label = f"{bucket}-{bucket + 9}"
        summary["per_score_bucket"][label] = group_stats(
            [
                record
                for record in records
                if int(record["signal"]["setup_score"] // 10 * 10) == bucket
            ]
        )
    for regime in sorted({record.get("regime", {}).get("market_regime", "unknown") for record in records}):
        summary["per_regime"][regime] = group_stats(
            [
                record
                for record in records
                if record.get("regime", {}).get("market_regime", "unknown") == regime
            ]
        )
    for regime in sorted({record.get("regime", {}).get("volatility_regime", "unknown") for record in records}):
        summary["per_volatility_regime"][regime] = group_stats(
            [
                record
                for record in records
                if record.get("regime", {}).get("volatility_regime", "unknown") == regime
            ]
        )
    for regime in sorted({record.get("regime", {}).get("combined_regime", "unknown") for record in records}):
        summary["per_combined_regime"][regime] = group_stats(
            [
                record
                for record in records
                if record.get("regime", {}).get("combined_regime", "unknown") == regime
            ]
        )
    return summary


def run_backtest(args):
    if not args.start_date or not args.end_date:
        raise ValueError("--start-date and --end-date are required for --mode backtest.")

    start_date = parse_session_date(args.start_date)
    end_date = parse_session_date(args.end_date)
    if end_date < start_date:
        raise ValueError("--end-date must be on or after --start-date.")

    benchmark = args.benchmark.strip().upper()
    symbols = parse_symbols(args.symbols, benchmark=benchmark)
    records = []
    seen_signal_keys = set()
    feed_name = args.feed

    for session_date in iter_session_dates(start_date, end_date):
        session_start, session_end = session_bounds(session_date)
        bars, feed_name = fetch_alpaca_bars(symbols, session_start, session_end, args.feed)
        if bars.empty:
            continue
        bars = bars.sort_values(["symbol", "timestamp"]).reset_index(drop=True)

        for signal_timestamp in iter_backtest_timestamps(
            session_date,
            entry_start_time=args.entry_start_time,
            entry_end_time=args.entry_end_time,
        ):
            bars_until_now = bars[bars["timestamp"] <= signal_timestamp].copy()
            if bars_until_now.empty:
                continue
            enriched = enrich_vwap_bars(bars_until_now, benchmark=benchmark)
            snapshot = latest_snapshot(enriched, benchmark=benchmark)
            regime = classify_market_regime(enriched, benchmark=benchmark)
            signals = generate_vwap_signals(snapshot, session_date, feed_name, benchmark=benchmark)
            signals = [
                signal
                for signal in signals
                if signal["setup_score"] >= args.min_score and signal["risk_reward"] >= args.min_rr
                and (args.allow_shorts or signal["direction"] != "short")
                and signal_passes_execution_filters(signal, args, regime=regime)
            ][: args.signal_limit]

            for signal in signals:
                key = backtest_signal_key(signal, args.backtest_dedupe)
                if key in seen_signal_keys:
                    continue
                seen_signal_keys.add(key)

                symbol_bars = bars[bars["symbol"] == signal["ticker"]].copy()
                signal_time = pd.Timestamp(signal["timestamp"])
                bars_after = symbol_bars[symbol_bars["timestamp"] > signal_time].copy()
                outcome = check_outcome(
                    signal,
                    bars_after,
                    timeout_minutes=args.timeout_minutes,
                    exit_strategy=args.exit_strategy,
                    profit_exit_minutes=args.profit_exit_minutes,
                )
                record = {
                    "session_date": session_date.isoformat(),
                    "evaluated_at": signal_timestamp.isoformat(),
                    "signal": signal,
                    "outcome": outcome,
                    "rr_achieved": round(rr_achieved(signal, outcome["pnl_pct"]), 4),
                    "regime": regime,
                }
                records.append(record)

    ensure_output_dir()
    with BACKTEST_RESULTS_JSONL.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(json_safe(record), sort_keys=True) + "\n")

    summary = summarize_backtest(records, args=args)
    summary.update(
        {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "symbols": symbols,
            "benchmark": benchmark,
            "feed": feed_name,
            "timeout_minutes": args.timeout_minutes,
            "exit_strategy": args.exit_strategy,
            "profit_exit_minutes": args.profit_exit_minutes,
            "initial_equity": args.initial_equity,
            "leverage": args.leverage,
            "entry_start_time": args.entry_start_time,
            "entry_end_time": args.entry_end_time,
            "min_score": args.min_score,
            "max_score": args.max_score,
            "blocked_market_regimes": sorted(parse_csv_set(args.blocked_market_regimes)),
            "blocked_volatility_regimes": sorted(parse_csv_set(args.blocked_volatility_regimes)),
            "backtest_dedupe": args.backtest_dedupe,
        }
    )
    BACKTEST_SUMMARY_JSON.write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    return summary


def build_trading_client():
    api_key, secret_key = resolve_api_keys()
    trading = import_alpaca_trading()
    return trading["TradingClient"](api_key=api_key, secret_key=secret_key, paper=True)


def build_options_data_client():
    api_key, secret_key = resolve_api_keys()
    _, OptionHistoricalDataClient, _ = import_alpaca_options_data()
    return OptionHistoricalDataClient(api_key=api_key, secret_key=secret_key)


def model_to_dict(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, dict):
        return value
    return {"repr": repr(value)}


def object_value(value, key, default=None):
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def enum_value(value):
    return getattr(value, "value", value)


def safe_int(value, default=0):
    numeric = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric):
        return default
    return int(numeric)


def trading_level_number(value, default=0):
    raw = str(enum_value(value)).lower()
    digits = "".join(character for character in raw if character.isdigit())
    if digits:
        return int(digits)
    return safe_int(value, default)


def option_contracts_from_response(response):
    contracts = object_value(response, "option_contracts", [])
    return contracts or []


def option_expiration_date(contract):
    expiration = object_value(contract, "expiration_date")
    if isinstance(expiration, datetime):
        return expiration.date()
    if isinstance(expiration, date):
        return expiration
    if expiration:
        return datetime.strptime(str(expiration), "%Y-%m-%d").date()
    return None


def option_quote_metrics(quote):
    if quote is None:
        return None
    bid = safe_float(object_value(quote, "bid_price"), 0.0)
    ask = safe_float(object_value(quote, "ask_price"), 0.0)
    if ask <= 0:
        return None
    mid = ((bid + ask) / 2.0) if bid > 0 else ask
    spread_pct = ((ask - bid) / mid) * 100.0 if mid > 0 and bid > 0 else 100.0
    return {
        "bid": round(float(bid), 4),
        "ask": round(float(ask), 4),
        "mid": round(float(mid), 4),
        "spread_pct": round(float(spread_pct), 2),
    }


def fetch_option_latest_quotes(symbols, args, option_data_client=None):
    symbols = [str(symbol).upper() for symbol in symbols if symbol]
    symbols = list(dict.fromkeys(symbols))
    if not symbols:
        return {}, DEFAULT_OPTION_FEED
    OptionsFeed, _, OptionLatestQuoteRequest = import_alpaca_options_data()
    feed, feed_name = resolve_option_feed(args.option_feed, OptionsFeed)
    client = option_data_client or build_options_data_client()
    response = client.get_option_latest_quote(
        OptionLatestQuoteRequest(symbol_or_symbols=symbols, feed=feed)
    )
    if response is None:
        return {}, feed_name
    if isinstance(response, dict):
        return {str(symbol).upper(): quote for symbol, quote in response.items()}, feed_name
    symbol = str(object_value(response, "symbol", symbols[0])).upper()
    return {symbol: response}, feed_name


def option_static_score(contract, signal, args):
    underlying_price = float(signal["last_price"])
    strike = safe_float(object_value(contract, "strike_price"))
    expiration = option_expiration_date(contract)
    if pd.isna(strike) or strike <= 0 or expiration is None:
        return None
    if not bool(object_value(contract, "tradable", True)):
        return None

    session_date = datetime.strptime(signal["session_date"], "%Y-%m-%d").date()
    dte = (expiration - session_date).days
    if dte < args.option_min_dte or dte > args.option_max_dte:
        return None

    open_interest = safe_int(object_value(contract, "open_interest"), 0)
    if open_interest < args.option_min_open_interest:
        return None

    direction = signal["direction"]
    moneyness = args.option_moneyness
    if moneyness == "slightly_otm":
        ideal_strike = underlying_price * (1.01 if direction == "long" else 0.99)
    elif moneyness == "itm":
        ideal_strike = underlying_price * (0.99 if direction == "long" else 1.01)
    else:
        ideal_strike = underlying_price

    strike_score = abs(strike - ideal_strike) / underlying_price * 100.0
    dte_score = abs(dte - args.option_target_dte) / max(args.option_max_dte - args.option_min_dte, 1)
    side_penalty = 0.0
    if moneyness == "slightly_otm":
        if direction == "long" and strike < underlying_price:
            side_penalty = 3.0
        if direction == "short" and strike > underlying_price:
            side_penalty = 3.0
    if moneyness == "itm":
        if direction == "long" and strike > underlying_price:
            side_penalty = 3.0
        if direction == "short" and strike < underlying_price:
            side_penalty = 3.0

    return {
        "score": strike_score + dte_score + side_penalty,
        "strike_price": round(float(strike), 4),
        "expiration_date": expiration.isoformat(),
        "dte": dte,
        "open_interest": open_interest,
    }


def fetch_option_contract_candidates(client, signal, args):
    trading = import_alpaca_trading()
    underlying = signal["ticker"].upper()
    underlying_price = float(signal["last_price"])
    session_date = datetime.strptime(signal["session_date"], "%Y-%m-%d").date()
    contract_type = (
        trading["ContractType"].CALL if signal["direction"] == "long" else trading["ContractType"].PUT
    )
    strike_range = max(0.01, args.option_strike_range_pct / 100.0)
    lower_strike = underlying_price * (1.0 - strike_range)
    upper_strike = underlying_price * (1.0 + strike_range)
    expiration_gte = session_date + timedelta(days=args.option_min_dte)
    expiration_lte = session_date + timedelta(days=args.option_max_dte)

    contracts = []
    page_token = None
    while True:
        request = trading["GetOptionContractsRequest"](
            underlying_symbols=[underlying],
            expiration_date_gte=expiration_gte,
            expiration_date_lte=expiration_lte,
            type=contract_type,
            strike_price_gte=str(round(lower_strike, 2)),
            strike_price_lte=str(round(upper_strike, 2)),
            limit=min(args.option_chain_limit, 1000),
            page_token=page_token,
        )
        response = client.get_option_contracts(request)
        contracts.extend(option_contracts_from_response(response))
        page_token = object_value(response, "next_page_token")
        if not page_token or len(contracts) >= args.option_chain_limit:
            break
    return contracts[: args.option_chain_limit]


def select_option_contract(trading_client, option_data_client, signal, args):
    if signal["direction"] == "short" and not args.allow_option_puts:
        return None, "bearish option signal skipped; pass --allow-option-puts"

    contracts = fetch_option_contract_candidates(trading_client, signal, args)
    ranked = []
    for contract in contracts:
        static = option_static_score(contract, signal, args)
        if static is None:
            continue
        ranked.append((static["score"], contract, static))
    ranked.sort(key=lambda item: item[0])
    ranked = ranked[: max(1, args.option_quote_limit)]
    if not ranked:
        return None, "no option contract passed DTE/strike/open-interest filters"

    symbols = [str(object_value(contract, "symbol", "")).upper() for _, contract, _ in ranked]
    quotes, option_feed_name = fetch_option_latest_quotes(symbols, args, option_data_client)
    candidates = []
    for static_score, contract, static in ranked:
        option_symbol = str(object_value(contract, "symbol", "")).upper()
        metrics = option_quote_metrics(quotes.get(option_symbol))
        if metrics is None:
            continue
        if metrics["spread_pct"] > args.option_max_spread_pct:
            continue
        if args.option_max_premium > 0 and metrics["ask"] > args.option_max_premium:
            continue

        raw_limit = min(
            metrics["ask"],
            metrics["mid"] * (1.0 + max(0.0, args.option_limit_offset_pct) / 100.0),
        )
        entry_limit = round_alpaca_price(raw_limit)
        if entry_limit <= 0:
            continue
        contract_cost = entry_limit * OPTION_CONTRACT_MULTIPLIER
        if contract_cost > args.notional_per_trade:
            continue

        candidates.append(
            {
                "selection_score": static_score + (metrics["spread_pct"] / 10.0),
                "option_symbol": option_symbol,
                "underlying_symbol": signal["ticker"].upper(),
                "contract_type": "call" if signal["direction"] == "long" else "put",
                "strike_price": static["strike_price"],
                "expiration_date": static["expiration_date"],
                "dte": static["dte"],
                "open_interest": static["open_interest"],
                "option_feed": option_feed_name,
                "bid": metrics["bid"],
                "ask": metrics["ask"],
                "mid": metrics["mid"],
                "spread_pct": metrics["spread_pct"],
                "entry_limit": entry_limit,
                "contract_cost": round(contract_cost, 2),
                "target_premium": round_alpaca_price(
                    entry_limit * (1.0 + args.option_take_profit_pct / 100.0)
                ),
                "stop_premium": round_alpaca_price(
                    max(0.01, entry_limit * (1.0 - args.option_stop_loss_pct / 100.0))
                ),
            }
        )

    if not candidates:
        return None, "no option contract passed quote/spread/budget filters"
    candidates.sort(key=lambda item: item["selection_score"])
    return candidates[0], None


def active_bot_underlyings_from_log(active_symbols):
    active_symbols = {str(symbol).upper() for symbol in active_symbols}
    underlyings = set()
    for payload in load_submitted_bot_orders().values():
        plan = payload.get("order_plan", {})
        if plan.get("instrument") != "option":
            continue
        if str(plan.get("symbol", "")).upper() in active_symbols:
            underlying = str(plan.get("underlying_symbol", "")).upper()
            if underlying:
                underlyings.add(underlying)
    return underlyings


def validate_account_for_options(account):
    level = object_value(account, "options_trading_level")
    approved_level = object_value(account, "options_approved_level")
    level = level if level is not None else approved_level
    if level is None:
        return
    if trading_level_number(level, 0) < 2:
        raise RuntimeError("Alpaca paper account needs options trading level 2 for long calls/puts.")


def validate_option_signal(
    signal,
    args,
    account_state,
    submitted_count,
    todays_order_keys,
    trading_client,
    option_data_client,
):
    symbol = signal["ticker"].upper()
    direction = signal["direction"]
    dedupe_key = f"{signal['session_date']}:{symbol}:{direction}:option"
    if submitted_count >= args.max_orders_per_run:
        return None, "max_orders_per_run reached"
    if account_state["open_position_count"] >= args.max_open_positions:
        return None, "max_open_positions reached"
    if symbol in account_state["position_symbols"]:
        return None, "existing underlying equity position"
    if symbol in account_state["open_order_symbols"]:
        return None, "existing underlying equity open order"
    active_symbols = account_state["position_symbols"] | account_state["open_order_symbols"]
    if symbol in active_bot_underlyings_from_log(active_symbols):
        return None, "existing bot option exposure"
    if dedupe_key in todays_order_keys:
        return None, "already submitted today"

    try:
        option_plan, skip_reason = select_option_contract(
            trading_client, option_data_client, signal, args
        )
    except Exception as exc:
        return None, f"option selection failed: {exc}"
    if skip_reason:
        return None, skip_reason

    qty = min(
        int(args.notional_per_trade // option_plan["contract_cost"]),
        int(args.option_max_contracts),
    )
    if qty < 1:
        return None, "notional too small for one option contract"
    estimated_notional = qty * option_plan["contract_cost"]
    if account_state["current_exposure"] + estimated_notional > args.max_total_exposure:
        return None, "max_total_exposure reached"

    return {
        "instrument": "option",
        "symbol": option_plan["option_symbol"],
        "underlying_symbol": symbol,
        "qty": qty,
        "estimated_notional": round(estimated_notional, 2),
        "dedupe_key": dedupe_key,
        "time_in_force": "day",
        **option_plan,
    }, None


def append_order_log(payload):
    ensure_output_dir()
    with ORDER_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(payload), sort_keys=True) + "\n")


def load_todays_order_keys(session_date):
    if not ORDER_LOG.exists():
        return set()
    keys = set()
    for line in ORDER_LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("session_date") == session_date.isoformat() and payload.get("status") == "submitted":
            key = payload.get("dedupe_key")
            if key:
                keys.add(key)
    return keys


def load_submitted_bot_orders(session_date=None):
    if not ORDER_LOG.exists():
        return {}
    orders = {}
    for line in ORDER_LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if session_date is not None and payload.get("session_date") != session_date.isoformat():
            continue
        if payload.get("status") != "submitted":
            continue
        symbol = str(payload.get("order_plan", {}).get("symbol", "")).upper()
        if symbol:
            orders[symbol] = payload
    return orders


def cancel_open_orders_for_symbol(client, symbol):
    trading = import_alpaca_trading()
    canceled = []
    open_orders = client.get_orders(
        trading["GetOrdersRequest"](status=trading["QueryOrderStatus"].OPEN, nested=True)
    )
    for order in open_orders:
        if str(getattr(order, "symbol", "")).upper() != symbol.upper():
            continue
        try:
            client.cancel_order_by_id(getattr(order, "id"))
            canceled.append(str(getattr(order, "id")))
        except Exception as exc:
            append_order_log(
                {
                    "logged_at": utc_now().isoformat(),
                    "session_date": utc_now().astimezone(NY_TZ).date().isoformat(),
                    "status": "cancel_failed",
                    "symbol": symbol,
                    "order_id": str(getattr(order, "id", "")),
                    "error": str(exc),
                }
            )
        for leg in getattr(order, "legs", None) or []:
            try:
                client.cancel_order_by_id(getattr(leg, "id"))
                canceled.append(str(getattr(leg, "id")))
            except Exception:
                pass
    return canceled


def round_alpaca_price(value):
    value = float(value)
    return round(value, 2) if value >= 1.0 else round(value, 4)


def get_account_state(client):
    trading = import_alpaca_trading()
    account = client.get_account()
    positions = client.get_all_positions()
    open_orders = client.get_orders(
        trading["GetOrdersRequest"](status=trading["QueryOrderStatus"].OPEN, nested=True)
    )
    position_symbols = {str(getattr(position, "symbol", "")).upper() for position in positions}
    open_order_symbols = {str(getattr(order, "symbol", "")).upper() for order in open_orders}
    exposure = sum(abs(float(getattr(position, "market_value", 0.0) or 0.0)) for position in positions)
    equity = safe_float(getattr(account, "equity", None), 0.0)
    buying_power = safe_float(getattr(account, "buying_power", None), 0.0)
    return {
        "account": account,
        "position_symbols": position_symbols,
        "open_order_symbols": open_order_symbols,
        "open_position_count": len(position_symbols),
        "current_exposure": exposure,
        "equity": equity,
        "buying_power": buying_power,
    }


def validate_account_for_trading(account):
    if bool(getattr(account, "trading_blocked", False)):
        raise RuntimeError("Alpaca paper account trading is blocked.")
    if bool(getattr(account, "account_blocked", False)):
        raise RuntimeError("Alpaca paper account is blocked.")
    status = getattr(account, "status", "")
    status_value = getattr(status, "value", status)
    status_name = getattr(status, "name", status_value)
    normalized_status = str(status_value or status_name or "").upper()
    if normalized_status not in {"ACTIVE", ""}:
        raise RuntimeError(f"Alpaca paper account status is {status_value or status_name or 'unknown'}.")


def resolve_trade_notional(args, account_state):
    if args.leverage <= 0:
        return float(args.notional_per_trade)
    equity = safe_float(account_state.get("equity"), 0.0)
    if equity <= 0:
        raise RuntimeError("Cannot size by leverage because Alpaca account equity is unavailable.")
    return equity * float(args.leverage)


def resolve_max_total_exposure(args, account_state):
    if args.leverage > 0 and args.max_total_exposure == DEFAULT_MAX_TOTAL_EXPOSURE:
        return resolve_trade_notional(args, account_state)
    return float(args.max_total_exposure)


def validate_signal(signal, args, account_state, submitted_count, todays_order_keys):
    symbol = signal["ticker"].upper()
    direction = signal["direction"]
    dedupe_key = f"{signal['session_date']}:{symbol}:{direction}"
    if submitted_count >= args.max_orders_per_run:
        return None, "max_orders_per_run reached"
    if direction == "short" and not args.allow_shorts:
        return None, "short skipped; pass --allow-shorts"
    if symbol in account_state["position_symbols"]:
        return None, "existing position"
    if symbol in account_state["open_order_symbols"]:
        return None, "existing open order"
    if dedupe_key in todays_order_keys:
        return None, "already submitted today"
    if account_state["open_position_count"] >= args.max_open_positions:
        return None, "max_open_positions reached"

    entry = float(signal["last_price"])
    target = float(signal["target_price"])
    invalidation = float(signal["invalidation_price"])
    if direction == "long" and not (target > entry > invalidation):
        return None, "invalid long target/stop geometry"
    if direction == "short" and not (target < entry < invalidation):
        return None, "invalid short target/stop geometry"
    target_notional = resolve_trade_notional(args, account_state)
    max_total_exposure = resolve_max_total_exposure(args, account_state)
    qty = int(target_notional // entry)
    if qty < 1:
        return None, "notional too small for one whole share"
    estimated_notional = qty * entry
    if account_state["current_exposure"] + estimated_notional > max_total_exposure:
        return None, "max_total_exposure reached"
    if account_state["buying_power"] > 0 and estimated_notional > account_state["buying_power"]:
        return None, "buying_power too low for leverage-sized order"
    return {
        "instrument": "equity",
        "symbol": symbol,
        "underlying_symbol": symbol,
        "qty": qty,
        "estimated_notional": round(estimated_notional, 2),
        "target_notional": round(target_notional, 2),
        "max_total_exposure": round(max_total_exposure, 2),
        "leverage": round(float(args.leverage), 4),
        "target_price": round_alpaca_price(target),
        "stop_price": round_alpaca_price(invalidation),
        "dedupe_key": dedupe_key,
        "time_in_force": args.order_time_in_force.lower(),
        "exit_strategy": args.exit_strategy,
        "profit_exit_minutes": args.profit_exit_minutes,
    }, None


def build_option_order_request(signal, order_plan):
    trading = import_alpaca_trading()
    time_in_force = getattr(
        trading["TimeInForce"],
        str(order_plan.get("time_in_force", "day")).upper(),
    )
    client_order_id = (
        f"local-opt-{signal['session_date'].replace('-', '')}-"
        f"{order_plan['underlying_symbol']}-{order_plan['contract_type'][0]}-"
        f"{datetime.now(timezone.utc):%H%M%S}"
    )[:48]
    return trading["LimitOrderRequest"](
        symbol=order_plan["symbol"],
        qty=order_plan["qty"],
        side=trading["OrderSide"].BUY,
        time_in_force=time_in_force,
        limit_price=order_plan["entry_limit"],
        position_intent=trading["PositionIntent"].BUY_TO_OPEN,
        client_order_id=client_order_id,
    )


def build_order_request(signal, order_plan):
    if order_plan.get("instrument") == "option":
        return build_option_order_request(signal, order_plan)

    trading = import_alpaca_trading()
    side = trading["OrderSide"].BUY if signal["direction"] == "long" else trading["OrderSide"].SELL
    time_in_force = getattr(
        trading["TimeInForce"],
        str(order_plan.get("time_in_force", DEFAULT_ORDER_TIME_IN_FORCE)).upper(),
    )
    client_order_id = (
        f"local-vwap-{signal['session_date'].replace('-', '')}-"
        f"{order_plan['symbol']}-{signal['direction'][0]}-{datetime.now(timezone.utc):%H%M%S}"
    )[:48]
    if order_plan.get("exit_strategy") != "fixed_target":
        return trading["MarketOrderRequest"](
            symbol=order_plan["symbol"],
            qty=order_plan["qty"],
            side=side,
            time_in_force=time_in_force,
            order_class=trading["OrderClass"].OTO,
            stop_loss=trading["StopLossRequest"](stop_price=order_plan["stop_price"]),
            client_order_id=client_order_id,
        )

    return trading["MarketOrderRequest"](
        symbol=order_plan["symbol"],
        qty=order_plan["qty"],
        side=side,
        time_in_force=time_in_force,
        order_class=trading["OrderClass"].BRACKET,
        take_profit=trading["TakeProfitRequest"](limit_price=order_plan["target_price"]),
        stop_loss=trading["StopLossRequest"](stop_price=order_plan["stop_price"]),
        client_order_id=client_order_id,
    )


def submit_signal(client, signal, order_plan, dry_run=False):
    request = build_order_request(signal, order_plan)
    payload = {
        "logged_at": utc_now().isoformat(),
        "session_date": signal["session_date"],
        "dedupe_key": order_plan["dedupe_key"],
        "status": "planned" if dry_run else "submitted",
        "signal": signal,
        "order_plan": order_plan,
        "order_request": model_to_dict(request),
    }
    if dry_run:
        append_order_log(payload)
        return {"status": "planned", "order": None}
    order = client.submit_order(request)
    payload["order"] = model_to_dict(order)
    append_order_log(payload)
    return {"status": "submitted", "order": order}


def option_premium_exit_decision(symbol, payload, args, option_data_client):
    plan = payload.get("order_plan", {})
    if plan.get("instrument") != "option":
        return None
    try:
        quotes, _ = fetch_option_latest_quotes([symbol], args, option_data_client)
    except Exception as exc:
        append_order_log(
            {
                "logged_at": utc_now().isoformat(),
                "session_date": utc_now().astimezone(NY_TZ).date().isoformat(),
                "status": "option_quote_failed",
                "symbol": symbol,
                "error": str(exc),
            }
        )
        return None
    metrics = option_quote_metrics(quotes.get(symbol.upper()))
    if not metrics or metrics["bid"] <= 0:
        return None

    target = safe_float(plan.get("target_premium"), np.nan)
    stop = safe_float(plan.get("stop_premium"), np.nan)
    exit_bid = metrics["bid"]
    if not pd.isna(target) and exit_bid >= target:
        return {
            "reason": "option_take_profit",
            "exit_bid": exit_bid,
            "target_premium": target,
            "stop_premium": stop,
            "spread_pct": metrics["spread_pct"],
        }
    if not pd.isna(stop) and exit_bid <= stop:
        return {
            "reason": "option_stop_loss",
            "exit_bid": exit_bid,
            "target_premium": target,
            "stop_premium": stop,
            "spread_pct": metrics["spread_pct"],
        }
    return None


def equity_profit_exit_decision(position, payload, args, age_minutes):
    plan = payload.get("order_plan", {})
    if plan.get("instrument") != "equity" or plan.get("exit_strategy") != "time_profit":
        return None
    if age_minutes < args.profit_exit_minutes:
        return None

    unrealized_pl = safe_float(getattr(position, "unrealized_pl", None), np.nan)
    unrealized_plpc = safe_float(getattr(position, "unrealized_plpc", None), np.nan)
    if (not pd.isna(unrealized_pl) and unrealized_pl > 0) or (
        not pd.isna(unrealized_plpc) and unrealized_plpc > 0
    ):
        return {
            "reason": "time_profit",
            "age_minutes": round(age_minutes, 2),
            "unrealized_pl": round(unrealized_pl, 4) if not pd.isna(unrealized_pl) else None,
            "unrealized_plpc": round(unrealized_plpc, 6) if not pd.isna(unrealized_plpc) else None,
        }
    return None


def manage_open_bot_positions(client, args, session_date):
    submitted_orders = load_submitted_bot_orders()
    if not submitted_orders:
        return []

    positions = {
        str(getattr(position, "symbol", "")).upper(): position
        for position in client.get_all_positions()
    }
    decisions = []
    now = utc_now()
    force_close = is_after_force_close_time(args, now=now)
    option_data_client = None

    for symbol, payload in submitted_orders.items():
        position = positions.get(symbol)
        logged_at = pd.to_datetime(payload.get("logged_at"), utc=True, errors="coerce")
        age_minutes = 0.0
        if not pd.isna(logged_at):
            age_minutes = max(0.0, (now - logged_at.to_pydatetime()).total_seconds() / 60.0)
        timeout_close = age_minutes >= args.live_timeout_minutes
        option_exit = None
        equity_exit = None
        if position is not None and payload.get("order_plan", {}).get("instrument") == "option":
            option_data_client = option_data_client or build_options_data_client()
            option_exit = option_premium_exit_decision(symbol, payload, args, option_data_client)
        if position is not None:
            equity_exit = equity_profit_exit_decision(position, payload, args, age_minutes)
        managed_exit = option_exit or equity_exit
        if not force_close and not timeout_close and not managed_exit:
            continue

        if managed_exit:
            reason = managed_exit["reason"]
        else:
            reason = "force_close_time" if force_close else "live_timeout"
        canceled_order_ids = cancel_open_orders_for_symbol(client, symbol)

        if position is None:
            decisions.append(
                {
                    "ticker": symbol,
                    "status": "managed_no_position",
                    "reason": reason,
                    "canceled_orders": len(canceled_order_ids),
                }
            )
            continue

        close_order = client.close_position(symbol)
        log_payload = {
            "logged_at": now.isoformat(),
            "session_date": session_date.isoformat(),
            "original_session_date": payload.get("session_date"),
            "status": "managed_close_submitted",
            "symbol": symbol,
            "reason": reason,
            "age_minutes": round(age_minutes, 2),
            "canceled_order_ids": canceled_order_ids,
            "managed_exit": managed_exit,
            "option_exit": option_exit,
            "close_order": model_to_dict(close_order),
        }
        append_order_log(log_payload)
        decisions.append(
            {
                "ticker": symbol,
                "status": "managed_close_submitted",
                "reason": reason,
                "canceled_orders": len(canceled_order_ids),
                "age_minutes": round(age_minutes, 2),
                "managed_exit": managed_exit,
                "option_exit": option_exit,
            }
        )
    return decisions


def run_once(args):
    if args.mode == "signals":
        signals, snapshot, session_date, feed_name = fetch_current_signals(args)
        return {
            "mode": "signals",
            "dry_run": True,
            "instrument": args.instrument,
            "session_date": session_date.isoformat(),
            "feed": feed_name,
            "signals": len(signals),
            "snapshot_rows": len(snapshot),
            "orders": 0,
            "decisions": [],
        }

    client = build_trading_client()
    if args.date:
        session_date = parse_session_date(args.date)
    elif args.dry_run:
        session_date = parse_session_date(None)
    else:
        session_date = utc_now().astimezone(NY_TZ).date()
    ny_today = utc_now().astimezone(NY_TZ).date()
    if not args.dry_run and session_date != ny_today:
        raise RuntimeError(
            f"Refusing armed paper orders for stale session {session_date.isoformat()}; "
            f"current New York date is {ny_today.isoformat()}."
        )
    management_decisions = []
    if not args.dry_run:
        clock = client.get_clock()
        if not bool(getattr(clock, "is_open", False)):
            raise RuntimeError("Alpaca market clock is closed; no paper orders submitted.")
        management_decisions = manage_open_bot_positions(client, args, session_date)
        if is_after_force_close_time(args) and not args.ignore_time_window:
            return {
                "mode": "paper",
                "dry_run": args.dry_run,
                "instrument": args.instrument,
                "session_date": session_date.isoformat(),
                "feed": args.feed,
                "signals": 0,
                "snapshot_rows": 0,
                "orders": 0,
                "decisions": management_decisions
                + [
                    {
                        "ticker": "ALL",
                        "status": "skipped",
                        "reason": "after force-close time; no new entries",
                    }
                ],
            }
        if not is_regular_intraday_window() and not args.ignore_time_window:
            return {
                "mode": "paper",
                "dry_run": args.dry_run,
                "instrument": args.instrument,
                "session_date": session_date.isoformat(),
                "feed": args.feed,
                "signals": 0,
                "snapshot_rows": 0,
                "orders": 0,
                "decisions": management_decisions
                + [
                    {
                        "ticker": "ALL",
                        "status": "skipped",
                        "reason": "outside 09:35-15:45 New York entry window",
                    }
                ],
            }
        if not is_entry_time_window(args) and not args.ignore_time_window:
            return {
                "mode": "paper",
                "dry_run": args.dry_run,
                "instrument": args.instrument,
                "session_date": session_date.isoformat(),
                "feed": args.feed,
                "signals": 0,
                "snapshot_rows": 0,
                "orders": 0,
                "decisions": management_decisions
                + [
                    {
                        "ticker": "ALL",
                        "status": "skipped",
                        "reason": (
                            f"outside configured {args.entry_start_time}-"
                            f"{args.entry_end_time} New York entry window"
                        ),
                    }
                ],
            }

    account_state = get_account_state(client)
    validate_account_for_trading(account_state["account"])
    option_data_client = None
    if args.instrument == "option":
        validate_account_for_options(account_state["account"])
        option_data_client = build_options_data_client()
    signals, snapshot, session_date, feed_name = fetch_current_signals(args, session_date=session_date)
    todays_order_keys = load_todays_order_keys(session_date)
    decisions = list(management_decisions)
    submitted_count = 0

    for signal in signals:
        if args.instrument == "option":
            order_plan, skip_reason = validate_option_signal(
                signal,
                args,
                account_state,
                submitted_count,
                todays_order_keys,
                client,
                option_data_client,
            )
        else:
            order_plan, skip_reason = validate_signal(
                signal, args, account_state, submitted_count, todays_order_keys
            )
        if skip_reason:
            decisions.append(
                {
                    "ticker": signal["ticker"],
                    "direction": signal["direction"],
                    "signal_type": signal["signal_type"],
                    "status": "skipped",
                    "reason": skip_reason,
                }
            )
            continue
        result = submit_signal(client, signal, order_plan, dry_run=args.dry_run)
        submitted_count += 1
        todays_order_keys.add(order_plan["dedupe_key"])
        account_state["open_order_symbols"].add(order_plan["symbol"])
        account_state["current_exposure"] += order_plan["estimated_notional"]
        decisions.append(
            {
                "ticker": signal["ticker"],
                "direction": signal["direction"],
                "signal_type": signal["signal_type"],
                "status": result["status"],
                "instrument": order_plan["instrument"],
                "qty": order_plan["qty"],
                "estimated_notional": order_plan["estimated_notional"],
                "target_notional": order_plan.get("target_notional"),
                "max_total_exposure": order_plan.get("max_total_exposure"),
                "leverage": order_plan.get("leverage"),
                "target_price": order_plan.get("target_price"),
                "stop_price": order_plan.get("stop_price"),
                "exit_strategy": order_plan.get("exit_strategy"),
                "profit_exit_minutes": order_plan.get("profit_exit_minutes"),
                "option_symbol": order_plan.get("option_symbol"),
                "contract_type": order_plan.get("contract_type"),
                "strike_price": order_plan.get("strike_price"),
                "expiration_date": order_plan.get("expiration_date"),
                "entry_limit": order_plan.get("entry_limit"),
                "target_premium": order_plan.get("target_premium"),
                "stop_premium": order_plan.get("stop_premium"),
                "spread_pct": order_plan.get("spread_pct"),
            }
        )

    return {
        "mode": "paper",
        "dry_run": args.dry_run,
        "instrument": args.instrument,
        "session_date": session_date.isoformat(),
        "feed": feed_name,
        "signals": len(signals),
        "snapshot_rows": len(snapshot),
        "orders": submitted_count,
        "decisions": decisions,
    }


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Local Alpaca VWAP paper bot.")
    parser.add_argument("--mode", choices=["paper", "signals", "backtest"], default="paper")
    parser.add_argument("--instrument", choices=["equity", "option"], default=DEFAULT_INSTRUMENT)
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    parser.add_argument("--date", default=None, help="Session date YYYY-MM-DD. Defaults to current NY session.")
    parser.add_argument("--start-date", default=None, help="Backtest start date YYYY-MM-DD.")
    parser.add_argument("--end-date", default=None, help="Backtest end date YYYY-MM-DD.")
    parser.add_argument("--feed", default=os.getenv("ALPACA_DATA_FEED", DEFAULT_FEED))
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--max-score", type=float, default=DEFAULT_MAX_SCORE)
    parser.add_argument("--min-rr", type=float, default=DEFAULT_MIN_RR)
    parser.add_argument("--timeout-minutes", type=int, default=60)
    parser.add_argument("--signal-limit", type=int, default=20)
    parser.add_argument(
        "--leverage",
        type=float,
        default=DEFAULT_LEVERAGE,
        help=(
            "Equity sizing multiplier. If > 0, per-trade notional becomes "
            "account equity * leverage and the default exposure cap follows it."
        ),
    )
    parser.add_argument("--initial-equity", type=float, default=DEFAULT_INITIAL_EQUITY)
    parser.add_argument("--notional-per-trade", type=float, default=DEFAULT_NOTIONAL_PER_TRADE)
    parser.add_argument("--max-orders-per-run", type=int, default=DEFAULT_MAX_ORDERS_PER_RUN)
    parser.add_argument("--max-open-positions", type=int, default=DEFAULT_MAX_OPEN_POSITIONS)
    parser.add_argument("--max-total-exposure", type=float, default=DEFAULT_MAX_TOTAL_EXPOSURE)
    parser.add_argument("--order-time-in-force", choices=["day", "gtc"], default=DEFAULT_ORDER_TIME_IN_FORCE)
    parser.add_argument("--live-timeout-minutes", type=int, default=DEFAULT_LIVE_TIMEOUT_MINUTES)
    parser.add_argument(
        "--exit-strategy",
        choices=["fixed_target", "timeout_stop", "time_profit"],
        default=DEFAULT_EXIT_STRATEGY,
    )
    parser.add_argument("--profit-exit-minutes", type=int, default=DEFAULT_PROFIT_EXIT_MINUTES)
    parser.add_argument("--force-close-time", default=DEFAULT_FORCE_CLOSE_TIME)
    parser.add_argument("--entry-start-time", default=DEFAULT_ENTRY_START_TIME)
    parser.add_argument("--entry-end-time", default=DEFAULT_ENTRY_END_TIME)
    parser.add_argument("--blocked-market-regimes", default=DEFAULT_BLOCKED_MARKET_REGIMES)
    parser.add_argument("--blocked-volatility-regimes", default=DEFAULT_BLOCKED_VOLATILITY_REGIMES)
    parser.add_argument(
        "--backtest-dedupe",
        choices=["none", "daily_symbol_direction", "daily_symbol_setup_direction"],
        default=DEFAULT_BACKTEST_DEDUPE,
    )
    parser.add_argument("--option-feed", choices=["indicative", "opra"], default=DEFAULT_OPTION_FEED)
    parser.add_argument("--option-min-dte", type=int, default=DEFAULT_OPTION_MIN_DTE)
    parser.add_argument("--option-max-dte", type=int, default=DEFAULT_OPTION_MAX_DTE)
    parser.add_argument("--option-target-dte", type=int, default=DEFAULT_OPTION_TARGET_DTE)
    parser.add_argument(
        "--option-moneyness",
        choices=["atm", "slightly_otm", "itm"],
        default="atm",
    )
    parser.add_argument("--option-strike-range-pct", type=float, default=DEFAULT_OPTION_STRIKE_RANGE_PCT)
    parser.add_argument("--option-max-spread-pct", type=float, default=DEFAULT_OPTION_MAX_SPREAD_PCT)
    parser.add_argument("--option-min-open-interest", type=int, default=DEFAULT_OPTION_MIN_OPEN_INTEREST)
    parser.add_argument("--option-max-premium", type=float, default=DEFAULT_OPTION_MAX_PREMIUM)
    parser.add_argument("--option-max-contracts", type=int, default=DEFAULT_OPTION_MAX_CONTRACTS)
    parser.add_argument("--option-take-profit-pct", type=float, default=DEFAULT_OPTION_TAKE_PROFIT_PCT)
    parser.add_argument("--option-stop-loss-pct", type=float, default=DEFAULT_OPTION_STOP_LOSS_PCT)
    parser.add_argument("--option-limit-offset-pct", type=float, default=DEFAULT_OPTION_LIMIT_OFFSET_PCT)
    parser.add_argument("--option-chain-limit", type=int, default=DEFAULT_OPTION_CHAIN_LIMIT)
    parser.add_argument("--option-quote-limit", type=int, default=DEFAULT_OPTION_QUOTE_LIMIT)
    parser.add_argument("--allow-option-puts", action="store_true")
    parser.add_argument("--allow-shorts", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ignore-time-window", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=DEFAULT_INTERVAL_SECONDS)
    return parser


def print_summary(summary):
    if summary["mode"] == "backtest":
        print(
            f"BACKTEST: {summary['total_signals']} signal(s), "
            f"win_rate={summary['win_rate']}%, profit_factor={summary['profit_factor']}, "
            f"expectancy={summary['expectancy_per_trade']}%."
        )
        account_curve = summary.get("account_curve") or {}
        if account_curve:
            print(
                f"ACCOUNT: leverage={account_curve['leverage']}x, "
                f"return={account_curve['total_return_pct']}%, "
                f"max_dd={account_curve['max_drawdown_pct']}%, "
                f"final_equity={account_curve['final_equity']}."
            )
        return
    mode = "SIGNALS" if summary["mode"] == "signals" else ("DRY RUN" if summary["dry_run"] else "ARMED PAPER")
    print(
        f"{mode}: {summary['orders']} order(s), {summary['signals']} signal(s), "
        f"{summary['snapshot_rows']} snapshot row(s), feed={summary['feed']}, "
        f"instrument={summary.get('instrument', 'equity')}."
    )
    for decision in summary["decisions"][:10]:
        if decision["status"] == "skipped":
            detail = " ".join(
                item
                for item in [
                    str(decision.get("ticker", "")),
                    str(decision.get("direction", "")),
                    str(decision.get("signal_type", "")),
                ]
                if item
            )
            print(f"- SKIP {detail}: {decision['reason']}")
        elif decision["status"] in {"managed_close_submitted", "managed_no_position"}:
            option_exit = decision.get("option_exit") or decision.get("managed_exit") or {}
            exit_detail = (
                f" exit_bid={option_exit.get('exit_bid')}"
                if option_exit.get("exit_bid") is not None
                else ""
            )
            print(
                f"- {decision['status'].upper()} {decision['ticker']}: "
                f"{decision['reason']} canceled_orders={decision.get('canceled_orders', 0)}"
                f"{exit_detail}"
            )
        elif decision.get("instrument") == "option":
            print(
                f"- {decision['status'].upper()} {decision['ticker']} {decision['direction']} "
                f"{decision['contract_type']} {decision['option_symbol']} "
                f"qty={decision['qty']} cost~{decision['estimated_notional']} "
                f"limit={decision['entry_limit']} tp_opt={decision['target_premium']} "
                f"stop_opt={decision['stop_premium']} spread={decision['spread_pct']}%"
            )
        else:
            exit_text = (
                f"exit={decision.get('exit_strategy')}"
                if decision.get("exit_strategy") != "fixed_target"
                else f"tp={decision['target_price']}"
            )
            leverage_text = (
                f" leverage={decision.get('leverage')}x"
                if decision.get("leverage")
                else ""
            )
            print(
                f"- {decision['status'].upper()} {decision['ticker']} {decision['direction']} "
                f"qty={decision['qty']} notional~{decision['estimated_notional']} "
                f"{exit_text} stop={decision['stop_price']}{leverage_text}"
            )


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.max_orders_per_run < 1:
        raise ValueError("--max-orders-per-run must be at least 1.")
    if args.leverage < 0:
        raise ValueError("--leverage must be zero or positive.")
    if args.initial_equity <= 0:
        raise ValueError("--initial-equity must be positive.")
    if args.notional_per_trade <= 0 or args.max_total_exposure <= 0:
        raise ValueError("Notional and exposure limits must be positive.")
    if args.timeout_minutes < 1:
        raise ValueError("--timeout-minutes must be at least 1.")
    if args.live_timeout_minutes < 1:
        raise ValueError("--live-timeout-minutes must be at least 1.")
    if args.profit_exit_minutes < 1:
        raise ValueError("--profit-exit-minutes must be at least 1.")
    parse_hhmm(args.force_close_time)
    entry_start = parse_hhmm(args.entry_start_time)
    entry_end = parse_hhmm(args.entry_end_time)
    if entry_end < entry_start:
        raise ValueError("--entry-end-time must be on or after --entry-start-time.")
    if args.max_score < args.min_score:
        raise ValueError("--max-score must be greater than or equal to --min-score.")
    if args.instrument == "option":
        if args.leverage > 0:
            raise ValueError("--leverage is only supported for equity orders; use --notional-per-trade as option premium budget.")
        if args.mode == "backtest":
            raise ValueError("--instrument option is for paper execution; backtest is still underlying-equity only.")
        if args.option_min_dte < 1 or args.option_max_dte < args.option_min_dte:
            raise ValueError("--option-max-dte must be greater than or equal to --option-min-dte.")
        if args.option_target_dte < args.option_min_dte or args.option_target_dte > args.option_max_dte:
            raise ValueError("--option-target-dte must sit between --option-min-dte and --option-max-dte.")
        if args.option_max_spread_pct <= 0:
            raise ValueError("--option-max-spread-pct must be positive.")
        if args.option_max_contracts < 1:
            raise ValueError("--option-max-contracts must be at least 1.")
        if args.option_stop_loss_pct <= 0 or args.option_stop_loss_pct >= 100:
            raise ValueError("--option-stop-loss-pct must be between 0 and 100.")
        if args.option_take_profit_pct <= 0:
            raise ValueError("--option-take-profit-pct must be positive.")
        if args.option_chain_limit < 1 or args.option_quote_limit < 1:
            raise ValueError("--option-chain-limit and --option-quote-limit must be at least 1.")

    if args.mode == "backtest":
        try:
            summary = run_backtest(args)
            summary["mode"] = "backtest"
            print_summary(summary)
            print(f"results: {BACKTEST_RESULTS_JSONL}")
            print(f"summary: {BACKTEST_SUMMARY_JSON}")
        except Exception as exc:
            print(f"Local VWAP backtest failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        return

    while True:
        try:
            summary = run_once(args)
            print_summary(summary)
        except Exception as exc:
            print(f"Local VWAP bot pass failed: {exc}", file=sys.stderr)
            if not args.loop:
                raise SystemExit(1) from exc
        if not args.loop:
            break
        time_module.sleep(max(30, int(args.interval_seconds)))


if __name__ == "__main__":
    main()
