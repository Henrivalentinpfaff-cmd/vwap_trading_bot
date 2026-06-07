# Local Alpaca VWAP Paper Bot

Eigenstaendiger lokaler Alpaca-Paper-Bot. Keine Equity-Vision-Imports, keine
Dashboard-Abhaengigkeit, keine Live-Money-Ausfuehrung. Der Trading-Client wird
immer mit `paper=True` erstellt.

## Setup

```bash
cd local_vwap_bot
python3 -m pip install -r requirements.txt
cp .env.example .env
```

Dann `.env` lokal mit deinen Alpaca-Paper-Keys fuellen.

## Scharfer Paper-Run

Sendet echte Alpaca-Paper-Bracket-Orders, wenn Signale vorhanden sind. Die
Defaults sind auf den aktuellen 1Y-Backtest enger gestellt: `TNA,TQQQ,SPY`,
Score `80-95`, Entry bis `11:59` New York, Low-Vol-Regime geblockt. Die
Exit-Logik ist `time_profit`: Stop-Loss bleibt aktiv, aber kein harter
Take-Profit; der Bot schliesst nach 15 Minuten, wenn die Position im Gewinn ist,
sonst nach Timeout/Stop.

```bash
python3 bot.py --feed iex
```

Automatisch alle 5 Minuten:

```bash
python3 bot.py --feed iex --loop --interval-seconds 300
```

Intraday-Paper-Loop mit aktiver Timeout-/EOD-Verwaltung:

```bash
python3 bot.py --symbols TNA,TQQQ,SPY --feed iex --notional-per-trade 300 --max-orders-per-run 1 --max-open-positions 1 --max-total-exposure 300 --order-time-in-force gtc --exit-strategy time_profit --profit-exit-minutes 15 --live-timeout-minutes 60 --force-close-time 15:50 --loop --interval-seconds 300
```

Leverage-Sizing:

```bash
python3 bot.py --symbols TNA,TQQQ,SPY --feed iex --leverage 1.5 --max-orders-per-run 1 --max-open-positions 1 --order-time-in-force gtc --exit-strategy time_profit --profit-exit-minutes 15 --live-timeout-minutes 60 --force-close-time 15:50 --loop --interval-seconds 300
```

Mit `--leverage 1.5` berechnet der Bot die Zielposition als
`account_equity * 1.5`. Bei 10k Equity waeren das ca. 15k Exposure. Wenn
`--max-total-exposure` nicht explizit gesetzt wird, folgt der Exposure-Cap im
Leverage-Modus automatisch dieser Zielposition. Alpaca muss die Buying Power
trotzdem akzeptieren.

Hinweis: `day`-Bracket-Legs laufen zum US-Handelsschluss aus. Der Bot nutzt
deshalb standardmaessig `gtc` und schliesst Bot-Positionen nach
`--live-timeout-minutes` oder ab `--force-close-time` aktiv per Market-Exit.

## Options-Paper-Modus

Der Optionsmodus handelt nicht direkt die Aktie, sondern nutzt das VWAP-Signal
auf dem Underlying und kauft einen Long Call. Bearishe Signale werden nur mit
`--allow-option-puts` als Long Put gehandelt. Es werden keine nackten Optionen
verkauft.

Dry Run:

```bash
python3 bot.py --instrument option --symbols TNA,TQQQ,SPY --feed iex --notional-per-trade 300 --max-total-exposure 600 --dry-run
```

Paper-Loop:

```bash
python3 bot.py --instrument option --symbols TNA,TQQQ,SPY --feed iex --notional-per-trade 300 --max-orders-per-run 1 --max-open-positions 1 --max-total-exposure 600 --option-min-dte 7 --option-max-dte 21 --option-moneyness atm --option-max-spread-pct 20 --option-take-profit-pct 25 --option-stop-loss-pct 15 --live-timeout-minutes 60 --force-close-time 15:50 --loop --interval-seconds 300
```

Wichtige Options-Regeln:

- `--notional-per-trade` ist im Optionsmodus das maximale Premium-Budget pro Trade.
- Der Bot kauft ganze Kontrakte; ein Kontrakt entspricht typischerweise 100 Aktien.
- Entry ist eine Limit-Order auf Basis von Mid/Ask und `--option-limit-offset-pct`.
- Exits werden im Loop ueber Options-Premium, Timeout oder Force-Close verwaltet.
- `--option-feed indicative` ist der Default; `opra` braucht passende Marktdatenrechte.

Nur Signale/Simulation ohne Order-Send:

```bash
python3 bot.py --symbols AAPL,MSFT,SPY --dry-run
```

Nur Signaldateien bauen:

```bash
python3 bot.py --mode signals --symbols AAPL,MSFT,NVDA,AMD,TSLA,SPY
```

Historischen Backtest laufen lassen:

```bash
python3 bot.py --mode backtest --start-date 2025-05-20 --end-date 2026-05-19 --symbols TNA,TQQQ,SPY --feed iex
```

Leverage-Backtest mit Equity-Curve und Drawdown:

```bash
python3 bot.py --mode backtest --start-date 2025-05-20 --end-date 2026-05-19 --symbols TNA,TQQQ,SPY --feed iex --initial-equity 10000 --leverage 2.0
```

Der Backtest schreibt zusaetzlich Regime-Auswertungen nach SPY-Struktur:
`per_regime`, `per_volatility_regime`, `per_combined_regime` und bei gesetztem
Leverage eine `account_curve` mit Return, Final Equity und Max Drawdown.

## Outputs

- `output/intraday_vwap_signals.csv`
- `output/intraday_vwap_signals.json`
- `output/intraday_vwap_snapshot.csv`
- `output/intraday_vwap_snapshot.json`
- `output/paper_orders.jsonl`
- `output/backtest_results.jsonl`
- `output/backtest_summary.json`

## Risk Defaults

- `--notional-per-trade 500`
- `--leverage 0` deaktiviert; bei `>0` wird `account_equity * leverage` genutzt
- `--max-orders-per-run 3`
- `--max-open-positions 5`
- `--max-total-exposure 2500`
- `--min-score 80`
- `--max-score 95`
- `--exit-strategy time_profit`
- `--profit-exit-minutes 15`
- `--entry-start-time 09:35`
- `--entry-end-time 11:59`
- `--blocked-volatility-regimes low_vol`
- `--backtest-dedupe daily_symbol_direction`
- `--order-time-in-force gtc`
- `--live-timeout-minutes 60`
- `--force-close-time 15:50`
- Shorts sind aus, bis `--allow-shorts` gesetzt wird.
- Scharfe Paper-Orders nur waehrend 09:35-15:45 New York.
- Historische Sessions werden fuer scharfe Paper-Orders geblockt.
