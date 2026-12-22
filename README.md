# ⚡ Macro Pulse: Macro Regime Dashboard, MCP Server & Fire TV App

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hf-macro-dashboard.streamlit.app/)
[![Google Cloud Run](https://img.shields.io/badge/Google%20Cloud%20Run-Live-4285F4?logo=google-cloud&logoColor=white)](https://macro-pulse-652787573242.us-central1.run.app)
[![Amazon Appstore](https://img.shields.io/badge/Amazon%20Appstore-Fire%20TV%20app%20live-FF9900?logo=amazon&logoColor=white)](https://www.amazon.com/gp/product/B0HKWHFJSS)
[![BigQuery](https://img.shields.io/badge/GCP-BigQuery-669DF6?logo=googlebigquery&logoColor=white)](https://cloud.google.com/bigquery)
[![Tests](https://github.com/sechan9999/macropulse-alexa-mcp/actions/workflows/tests.yml/badge.svg)](https://github.com/sechan9999/macropulse-alexa-mcp/actions/workflows/tests.yml)
[![Daily Quant Signal](https://github.com/sechan9999/macropulse-alexa-mcp/actions/workflows/daily-quant-signal.yml/badge.svg)](https://github.com/sechan9999/macropulse-alexa-mcp/actions/workflows/daily-quant-signal.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

> **Which repository is this?** The source of truth is **[sechan9999/macropulse-alexa-mcp](https://github.com/sechan9999/macropulse-alexa-mcp)**. **[sechan9999/hf-macro-dashboard](https://github.com/sechan9999/hf-macro-dashboard)** is a read-only mirror that Streamlit Community Cloud deploys from; it is overwritten on every merge, so open issues and pull requests in `macropulse-alexa-mcp`.

**Macro Pulse** is a macro research and education project. One Python quant core classifies the market regime (Risk-On / Neutral / Risk-Off from credit spreads and volatility), forecasts the S&P 500's 12-month return, stress-tests portfolios and builds SEC-filing-based equity reports. It serves three front ends:

* a **14-tab Streamlit dashboard** ([hf-macro-dashboard.streamlit.app](https://hf-macro-dashboard.streamlit.app/));
* a self-hosted **MCP server** on Google Cloud Run (9 tools over Streamable HTTP);
* a **Fire TV app** (Expo + react-native-tvos) that reads the same AWS endpoint, **live on the [Amazon Appstore](https://www.amazon.com/gp/product/B0HKWHFJSS)**.

**Point-in-time by design.** The regime score and the expected-return model only use data that was available at each date: expanding z-scores, and a 12-month training embargo before each forecast. When FRED or Yahoo data is unavailable, the app and the voice tools say so instead of substituting made-up numbers. CI runs 286 offline tests, including a noise leakage test that fails if the forecast model shows any skill on pure-noise returns. From October 2026 a monthly **forward log** records what the live models say before the outcome is known, under rules fixed in advance in [`docs/validation/preregistration.md`](docs/validation/preregistration.md). The historical validation under those rules is in [`docs/validation/report.md`](docs/validation/report.md): the regime score separates calm from volatile months (significant), while the 12-month return forecast, the default backtest strategy and the DCF ranking show no skill so far, and the 99% VaR under-covers.

Built with **Streamlit**, **Plotly**, **yfinance**, **FRED**, **SEC EDGAR**, **scikit-learn**, **AWS (ECS, ECR, S3, Bedrock)** and **Google Gemini**.

---

## 🔗 Live Deployments

* **Demo video (YouTube)**: [https://youtu.be/ZG16Hc_mJDo](https://youtu.be/ZG16Hc_mJDo)
* **Alexa+ voice demo (YouTube)**: [https://youtu.be/61LGgRkZlzU](https://youtu.be/61LGgRkZlzU) — Alexa+ answering through the MCP server
* **Google Cloud Run (Serverless GCP Deployment)**: [https://macro-pulse-652787573242.us-central1.run.app](https://macro-pulse-652787573242.us-central1.run.app)
* **Streamlit Community Cloud**: [https://hf-macro-dashboard.streamlit.app/](https://hf-macro-dashboard.streamlit.app/)
* **GitHub Repository (source)**: [https://github.com/sechan9999/macropulse-alexa-mcp](https://github.com/sechan9999/macropulse-alexa-mcp)
* **Deploy mirror for Streamlit Cloud**: [https://github.com/sechan9999/hf-macro-dashboard](https://github.com/sechan9999/hf-macro-dashboard) (read-only; synced from the source repo)

> **Where to make changes:** open PRs in [macropulse-alexa-mcp](https://github.com/sechan9999/macropulse-alexa-mcp). Every push to its `main` is mirrored into `hf-macro-dashboard` (the repo Streamlit Cloud deploys) by `.github/workflows/sync-hf-dashboard.yml` — one-way, `signals/` and `.github/workflows/` excluded, so code edited directly in `hf-macro-dashboard` is overwritten on the next sync.

### Deploy-mirror sync token (`HF_DASHBOARD_PUSH_TOKEN`)

The sync workflow pushes to a *different* repository, which the built-in `GITHUB_TOKEN` cannot do, so it authenticates with a fine-grained personal access token:

* **Purpose**: check out and push to `sechan9999/hf-macro-dashboard` in `.github/workflows/sync-hf-dashboard.yml`. Nothing else uses it — the app and MCP server never call the GitHub API, and the other workflows (daily signals, validation) push only to this repo with the built-in token.
* **Permissions**: repository access limited to `hf-macro-dashboard` only, **Contents: Read and write**. No `workflow` scope (deliberate — that is why `.github/workflows/` is excluded from the mirror).
* **Stored as**: the Actions secret `HF_DASHBOARD_PUSH_TOKEN` in **this** repo (Settings → Secrets and variables → Actions). It is not in Streamlit secrets or Cloud Run environment variables.
* **If it expires**: the sync workflow fails — at the "Check the push token is configured" step if the secret is missing, or at the `hf-macro-dashboard` checkout step with an authentication error if the token has expired. There is no fallback. The deployed Streamlit app keeps running on the last synced code, but merges to `main` stop reaching it; the daily signal bot and the Cloud Run MCP server are unaffected.
* **Renewal**: fine-grained tokens do not auto-renew. Before expiry, regenerate the token (GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens) keeping the same repository and Contents permission, then update the `HF_DASHBOARD_PUSH_TOKEN` secret value in this repo. Verify by running the "Sync to hf-macro-dashboard" workflow manually (Actions → Run workflow) or pushing to `main` and checking the run succeeds. The expiry date lives only on the GitHub token settings page — check it there when renewing and note it in your calendar.


---

## 🎯 14 Analytical Modules

The platform is structured into 14 dedicated analytical tabs, each equipped with its own **"How to Read · Math · HF Terms"** institutional methodology expander:

### 1. 📈 Performance & Benchmark Tear Sheet
* **Cumulative Return (Base = 100)**: Strategy and S&P 500 total return tracked against the SPY ETF benchmark.
* **Rolling Drawdown & Underwater Curve**: Visualizes peak-to-trough decline severity and recovery durations.
* **Monthly Return Distributions**: Log-return histograms displaying skewness and tail-risk behavior.
* **Full Hedge Fund Tear Sheet**: Sharpe Ratio and Sortino Ratio (both in excess of the 3-month T-bill rate, ^IRX; Sortino divides by the downside deviation $\sqrt{\text{mean}(\min(r - r_f, 0)^2)}$ over all months), Calmar Ratio, Maximum Drawdown (MDD), Win Rate, Profit Factor, and Jensen's Alpha and Beta vs SPY on excess returns.

### 2. 🌍 Macro & Rates
* **10Y Treasury Yield (^TNX)**: The global discount rate driving equity duration and valuation multiples.
* **Credit Spreads (BAA - AAA)**: Moody's corporate credit spread from FRED (official API with `FRED_API_KEY`, falling back to the keyless `fredgraph.csv` endpoint). If FRED is unreachable the series is shown as unavailable; no proxy is substituted.
* **Yield-Curve Slope (10Y - 2Y)**: Classic recession barometer tracking inversion and un-inversion phases.
* **Realized Volatility Structure**: 3-Month vs. 12-Month realized volatility divergence indicating market regime stress.

### 3. 🔍 Macro Regime Classification
* Rule-based regime engine classifying market conditions into **Risk-On 🟢**, **Neutral 🟡** or **Risk-Off 🔴** (thresholds ±0.5 on the stress score).
* Stress score = z(credit spread) + z(12-month realised vol), using **expanding** means and standard deviations (data up to each month only, at least 36 months), so a past month's label never depends on later data. Months without enough history or without FRED data are **Unavailable ⚪**.
* The Alexa+ MCP server and the Fire TV API use the same model (`src/macro_model.py`), so voice, TV and dashboard agree.
* Provides regime-conditional return distributions, Sharpe ratios and win rates.

### 4. 🤖 Expected Returns (Ridge Regression)
* Expanding-window Ridge regression on macro features (10Y yield, credit spread, curve slope, volatility, momentum, regime score), refit every month.
* **Validation:** out of sample since 1985 it does worse than the historical-mean forecast (OOS R² −46%, [report](docs/validation/report.md#stage-2-expected-return-model-h2)); treat it as a teaching example of a point-in-time forecast, not as a signal.
* Each month's model is trained only on months whose 12-month outcome was already known then (12-month embargo), and the last point is **today's** forecast.
* The ±1σ band is the spread of the model's **realised out-of-sample errors**, and the realised line is the actual return over the 12 months each forecast was about.
* **Offline research pipeline** (`run_backtest.py`): expanding-window GMM regimes feeding a regime-conditional Ridge model and a CVaR-optimised ETF portfolio. After every monthly refit the GMM components are sorted by their mean credit spread, so `pR0` is always the calmest regime and `pR2` the most stressed (GMM numbering is otherwise arbitrary and changes between fits). FRED macro values are dated by their release, not their reference month (e.g. March CPI is first used at the end of April); revisions are not modelled, since FRED serves the current vintage.

### 5. 📊 High-Throughput Stock Screener
* Multi-threaded screener utilizing Python's `ThreadPoolExecutor` for parallel data acquisition (~70% faster than sequential queries).
* Computes real-time YTD performance, RSI(14), 200-day SMA trend alignment, and exportable CSV tables.

### 6. 📉 Technical Analysis & Weekly Buy Zone Scanner
* **Interactive Candlestick Workbench**: Dual moving averages (SMA 20/50/200), Bollinger Bands, VWAP, RSI, MACD, OBV, and Rate-of-Change.
* **Weekly Buy Zone Scanner**: Multi-ticker institutional panel resampling daily data to weekly Friday closes across large caps (e.g., NVDA, MSFT, TSM, ASML, AMZN, GOOGL, AVGO, LLY, V, COST). Evaluates 20/50-week SMAs, 14-week RSI, and weekly MACD to classify tickers into *Strong Buy*, *Pullback*, *Trend Continuation*, or *Avoid (Extended)*.

### 7. 🎲 Risk Simulation (Monte Carlo Engine)
* Simulates 1,000 to 10,000 forward paths with one of two return models:
  * **Gaussian**: normal monthly log returns from the chosen μ and σ (geometric Brownian motion).
  * **Bootstrap**: resamples actual S&P 500 monthly returns since 2005 in blocks of 1-12 months, so fat tails, skew and short-range volatility clustering come from the data instead of a normal assumption. It can only replay magnitudes that already happened.
* Probability fan charts with Value-at-Risk (**VaR 95% / 99%**) and Conditional Value-at-Risk (**CVaR / Expected Shortfall**) read from the simulated distribution.

### 8. ✨ AI Macro Analyst
* Ingests real-time dashboard data (macro regime scores, Treasury yields, credit spreads, drawdown metrics, volatility, momentum).
* Powered by **Google Gemini** (`gemini-3.6-flash`, google-genai SDK) or **Amazon Bedrock** (default `amazon.nova-pro-v1:0`). The model may only quote numbers from the dashboard data it is given, and analysis is paused when live macro data is incomplete.
* Provides institutional briefings across 5 modes:
  1. *Full Macro Briefing*
  2. *Regime Deep-Dive*
  3. *Risk Assessment & Tail-Risk Review*
  4. *Tactical Investment Outlook*
  5. *Custom Financial Analyst Q&A*

### 9. 🔥 NVDA Danger Zone & Micro Footprint
* Specialized single-name market structure risk monitor for NVIDIA (NVDA):
  * **Composite Danger Index (0 to 1)**: Blends RSI extension, ATR volatility, relative volume surges, VIX levels, and 50-day SMA distance.
  * **Micro Footprint Block Trade Detection**: Highlights institutional volume spikes (>2× 20-day average).
  * **Synthetic Order-Flow Imbalance Proxy**: Evaluates buying dominance vs. aggressive supply.
  * **Peer Group Benchmark**: Normalized performance overlay against semiconductor peers (SOXX, AMD, TSM, AVGO, MU).

### 10. 📊 Walk-Forward Strategy Backtest
* No-lookahead, walk-forward backtest of an SPY/Cash/Short allocation engine.
* Configurable with three independent quantitative gates:
  1. *Macro Regime Filter* (hold long only when the point-in-time regime is not Risk-Off)
  2. *12-1 Cross-Sectional / Time-Series Momentum* (Jegadeesh & Titman)
  3. *Faber 10-Month Moving Average Rule*
* Implements a strict $T+1$ execution lag (`.shift(1)`), linear transaction costs (default 5 bps turnover slippage), equity curves, and side-by-side strategy vs. buy-and-hold metrics. The cash leg earns the 3-month T-bill yield quoted at the start of each month (the page says so if the T-bill series is unavailable and 0% is used).

### 11. 🎯 Quant Signals & Volatility Breakouts
* **Volatility-Aware Multi-Asset Screener**:
  * **14-day ATR%**: Normalizes price volatility as a percentage of current price.
  * **20-day Annualized Realized Volatility**: Historical standard deviation scaled to 252 trading days.
  * **Bollinger Bandwidth Percentile (BBW %)**: Identifies volatility squeeze regimes (BBW in the lower 20th percentile over 252 days).
  * **Volatility Breakout Detector**: Alerts when price pierces upper/lower Bollinger Bands following an expansion from a squeeze.
  * **Additive Scoring Engine (-100 to +100)**: Translates trend, momentum, RSI, and volatility squeeze into actionable signals (*Strong Long*, *Long*, *Neutral*, *Short*, *Strong Short*).

### 12. 🎙️ Alexa+ Institutional Copilot & MCP Terminal
* **Model Context Protocol (MCP)**: Streamable HTTP (spec 2025-11-25) and legacy SSE transports.
* **Voice & Multimodal Simulation**: Interactive browser voice input, audio speech synthesis (TTS), and Echo Show / Fire TV multimodal visual cards.
* **9 MCP tools**: morning brief, equity report, macro regime, rates and spreads (10Y yield, 10Y-3M slope, FRED Baa-Aaa spread), Monte Carlo VaR/CVaR, FOMC shock test, NVDA danger zone, volatility-squeeze scan, and a static 12-month S&P 500 reference estimate (labelled as static, not a live forecast).
* **Developer Telemetry**: Live JSON-RPC request/response payload inspector with sub-500ms execution latency.

### 13. 🏦 Multi-Asset Portfolio Sync & FOMC Shock Desk
* **Read-Only Brokerage Connectors**: Synchronize multi-asset holdings via Alpaca Read-Only API, Interactive Brokers (IBKR) Flex Query, Plaid schema, or institutional presets (Macro Balanced, Tech Growth, Risk Parity, All-Weather).
* **Cross-Asset VaR & Expected Shortfall**: Full variance-covariance matrix across Equities, Fixed Income/Duration (TLT, IEF, SHY), Commodities (GLD, USO), and Crypto (BTC-USD, ETH-USD) computing 30-day VaR (95%/99%) and marginal component risk.
* **FOMC Rate Decision Shock Matrix**: instantaneous scenario stress test. The shock sizes below are hand-set scenario assumptions, not estimates from past FOMC days:
  * *Hawkish Surprise (+50 bps Hike)*: Duration hit (-4.8% TLT), equity multiple compression (-3.5%), USD surge.
  * *Dovish Pivot (-50 bps Cut)*: Bond rally (+5.2% TLT), tech equity expansion (+4.1%), Gold rally (+3.4%).
  * *Stagflationary Inversion*: Curve inverts -50 bps, credit spreads widen +120 bps, stocks fall -6.8%, Gold gains +5.2%.
  * *March 2020 Liquidity Crunch*: Correlated liquidation test across all risk assets.
* **Big-screen view**: high-contrast, large-type layout for wall displays.
* **Audio chimes**: procedural audio cues in the browser when Bollinger squeeze breakouts, credit-spread divergences or FOMC shocks occur.

### 14. 📑 Equity Report (ticker in, research pack out)
* **Four downloads per ticker**: Excel DCF model with live formulas (edit the yellow assumption cells and everything recalculates), Word research note, offline HTML DCF dashboard, or all of it as a zip. Files are built in memory, nothing is written to disk.
* **Data**: prices and splits from Yahoo Finance, fundamentals from **SEC EDGAR XBRL 10-K and 10-Q** filings (trailing twelve months to the latest quarter, restatements win, multi-class share counts summed, split-adjusted EPS, no look-ahead in the P/E band). ETFs and foreign 20-F/40-F filers (e.g. TSM, ASML) are refused with a clear message instead of a currency-mismatched DCF.
* **Valuation**: FCFF DCF (CFO − CapEx + after-tax interest) on a trailing-twelve-month base, discounted from the price date; FCFF margin starts at the TTM margin and, when that is below the median FCFF margin of the last 5 fiscal years (a capex surge), fades linearly to that median by year 5; year-1 growth from the latest 10-Q year-to-date, decaying to terminal growth over 10 years (2-year half-life). CAPM with the live 10Y yield and a Blume-adjusted beta (2y weekly + 5y monthly). WACC × g sensitivity, bear/base/bull scenarios scaled to the growth rate, **reverse DCF** (price-implied growth and WACC), per-share values on diluted shares (latest diluted/basic ratio), P/E and P/B bands, football-field chart. The rule-based rating scores valuation continuously (1 point per 10% upside, capped at ±3), at half weight when the price lies outside the bear–bull range. Growth, FCFF margin and beta can be overridden in the tab.
* **Calibration check (AVGO, 15 Oct 2026, live SEC + Yahoo data)**: the earlier engine (FY base, growth capped at 20%, 5-year cliff, stale net debt) valued AVGO at **$67 vs a $338 price** with every scenario 70–88% below it. The current engine uses TTM revenue $89.1B, 10-Q YTD growth +55% (clipped to 50%), net debt $35.4B, FCFF margin 46.9%, and 1.0254× dilution, and gives **$303 probability-weighted** (bear $134 / bull $485, bracketing the $344 price). The reverse DCF says the price implies 63% year-1 growth or a 10.2% WACC; an independent reviewer model landed at $300.
* **Macro-regime overlay**: the dashboard's Risk-On / Neutral / Risk-Off call sets the scenario weights (20/50/30 · 25/50/25 · 40/45/15) and shifts the ERP (−0.25pp / 0 / +0.50pp). The report also shows the neutral-weight value for comparison.
* **Technicals**: Monthly (3y) / Weekly (12m) / Daily (6m) candles with MACD, slow stochastic (KD), RSI, Bollinger, ADX, support/resistance and a 17-pattern candlestick + indicator screen (`bullish_count`, `bearish_count`, `bull_score`, `bear_score`, `overall`).
* **Cross-tab links**: target touch probabilities use the drift implied by the Expected Returns tab's Ridge S&P 500 forecast (CAPM; the driftless value is shown alongside), the tab-13 FOMC shock scenarios are overlaid on the WACC × g sensitivity grid (H / D / S / L badges + table, also as live formulas in Excel), and every Buy Zone scanner row links to its report.
* **Narrative**: rule-based rating first, then optional Gemini / Bedrock text that may only quote numbers from the JSON context.
* **Alexa+**: "Alexa, give me an equity report on Apple" → spoken summary + Fire TV APL card (scenario footer); new MCP tool `get_equity_report`; the Alexa+ tab shows the same four downloads. Deep link: `?ticker=AAPL` opens the app on the Equity Report tab with the report already generated.
* **Secrets**: set `SEC_USER_AGENT="Your Name you@example.com"` (SEC fair-access policy). Optional: `EQUITY_REPORT_WARM` (tickers prefetched by the MCP server, default `AAPL,MSFT,NVDA,AMZN,GOOGL`), `MACROPULSE_APP_URL` (base URL for `?ticker=` report links, default `https://hf-macro-dashboard.streamlit.app/`).

---

## 📺 Amazon Fire TV App

The Fire TV companion app lives in [`firetv-app/`](firetv-app/) (Expo + react-native-tvos, built as an APK with EAS Build) and is **live on the Amazon Appstore for Fire TV**: [https://www.amazon.com/gp/product/B0HKWHFJSS](https://www.amazon.com/gp/product/B0HKWHFJSS) (version 1.0.2).
* **What it shows**: macro regime card, S&P 500, 10-year yield, curve slope, 12-month realised vol, the NVDA danger index and watchlist signals, refreshed every 5 minutes. No sign-in.
* **Data**: the same AWS endpoint as the MCP server (`/api/regime`, `/api/watchlist-signals`, `/api/nvda-danger`). When live data is incomplete the API returns 503 and the app shows an error instead of placeholder numbers. `as_of` is the date of the latest S&P 500 close, not the start of the month.
* **10-foot UI**: D-pad navigation with a collapsible side menu and visible focus outlines.
* **Build and store assets**: see [`firetv-app/README.md`](firetv-app/README.md); listing images are generated by `firetv-app/make_assets.py`.

Voice and screens on Alexa devices come from the Alexa skill in [`skills/macropulse-alexa/`](skills/macropulse-alexa/) (APL 2024.1 cards on Fire TV and Echo Show), for example *"Alexa, ask MacroPulse for today's market regime"* or *"Alexa, show the NVDA Danger Zone on the TV"*. The earlier web prototype is in [`firetv/`](firetv/).

---

## ☁️ 1-Click AWS Marketplace & CloudFormation Release

Deploy MacroPulse to a dedicated enterprise AWS environment in under 5 minutes:

[![Launch Stack](https://s3.amazonaws.com/cloudformation-examples/cloudformation-launch-stack.png)](aws/README_AWS_MARKETPLACE.md)

* **Architecture**: AWS ECS Fargate serverless container, Application Load Balancer (ALB), multi-AZ VPC, and AWS Secrets Manager for FRED, Gemini, and Brokerage credentials.
* **Template**: [`aws/cloudformation.yaml`](aws/cloudformation.yaml)
* **Automated Deploy Script**: Run `./aws/deploy_cfn.sh macropulse-prod us-east-1`
* **Documentation**: See [`aws/README_AWS_MARKETPLACE.md`](aws/README_AWS_MARKETPLACE.md) for full configuration options.

---

## 🤖 Pre-Market Automation & Scheduled Scans

Macro Pulse features headless alerting that runs outside the UI:

### 1. Headless CLI Alert Runner
Run scans from the terminal or pipe results directly into automated pipelines:
```bash
python scripts/daily_signal_alert.py --tickers "NVDA,AAPL,MSFT,SPY,QQQ" --period 1y --top 8
```

### 2. GitHub Actions Scheduled Workflow
[`.github/workflows/daily-quant-signal.yml`](.github/workflows/daily-quant-signal.yml) runs every weekday at **12:00 UTC** (about 8:00 ET, before the open):
* Runs `scripts/daily_signal_alert.py --period 1y --top 8` on the default universe.
* Publishes the result to the workflow summary and commits a dated snapshot to `signals/`, which the MCP server's morning brief reads.

---

## MCP Server (Streamable HTTP)

A self-hosted **Model Context Protocol** server (official Python MCP SDK, stateless Streamable HTTP, spec 2025-11-25) exposes 9 tools to MCP clients. The public deployment runs on **Google Cloud Run** (service `macropulse-mcp`, project `electoral-hub-510410`, `us-central1`):

* **MCP endpoint**: `https://<service-hash>-uc.a.run.app/mcp` (try it with `npx @modelcontextprotocol/inspector`, transport *Streamable HTTP*)
* The same service serves `/health`, `/privacy`, `/terms` and the Fire TV app's `/api/*`.
* Prices and FRED series are served from caches that refresh in the background, so tools answer fast. When live data cannot be fetched, a tool returns an error instead of a guess.

### Run it locally
```bash
pip install -r requirements-mcp.txt
python run_mcp_server.py --port 8000
```
Local endpoints: `http://localhost:8000/mcp` (Streamable HTTP), `/sse` and `/messages/` (legacy SSE), `/health`.

### Deploy the container
The MCP server has its own image; build it from **`Dockerfile.mcp`** (the default `Dockerfile` is the Streamlit dashboard). On Google Cloud, Cloud Run builds it from source:
```bash
gcloud run deploy macropulse-mcp --source . --dockerfile Dockerfile.mcp \
  --project electoral-hub-510410 --region us-central1 --port 8080 \
  --allow-unauthenticated --set-env-vars GCP_PROJECT=electoral-hub-510410,GCP_LOCATION=us-central1
```
Set `SEC_USER_AGENT="Your Name you@example.com"` on the service (SEC fair-access policy) and **`FRED_API_KEY`** ([free key](https://fredaccount.stlouisfed.org/apikeys)) as a Secret Manager secret. FRED's keyless CSV endpoint can hang when called from cloud hosts; without FRED data the regime tools answer "unavailable" rather than guess. Gemini is served by Vertex AI with the runtime service account — no API key.

---

## ✅ Tests & Data Integrity

```bash
python -m pytest -q --ignore=tests/test_alexa_mcp.py   # offline suite (what CI runs)
python -m pytest -q tests/test_alexa_mcp.py            # live-data smoke test of the MCP tools
```
* **Noise leakage test** (`tests/test_leakage.py`): returns are pure noise and features are persistent AR(1) noise, so nothing can be forecast. The model's out-of-sample correlation must stay below 0.10; the pre-fix model scores +0.20 to +0.32, and a second test checks that the check still catches it.
* **Point-in-time tests** (`tests/test_macro_model.py`, `tests/test_mcp_regime.py`): rewriting data after a date must not change the regime, forecast or error band computed at that date. The MCP regime must match the dashboard's model and must not depend on VIX.
* **Historical validation** (`validation/`, `tests/test_validation_*.py`, `.github/workflows/validation.yml`): the six pre-registered stages (data integrity with ALFRED vintages, pandera checks and two price sources; the expected-return model with a Welch-Goyal replication, Clark-West and permutation tests; the regime against NBER and an HMM; Deflated Sharpe, PBO and SPA for the backtest; Kupiec, Christoffersen, Basel and Acerbi-Székely for the VaR; FSDS reconciliation, Damodaran and a point-in-time S&P 500 rank-IC test for the DCF) run in GitHub Actions on SHA-256-pinned raw data and write [`docs/validation/report.md`](docs/validation/report.md).
* **Forward log** (`validation/`, `tests/test_forward_log.py`): on the 1st of each month `.github/workflows/forward-log.yml` records the live regime, the 12-month expected return and its benchmark, the strategy's next position, the SPY VaR and five equity reports, with SHA-256 snapshots of the inputs, in a hash-chained file. CI rejects any edit to a past record. Forecasts are scored only after their outcome window closes, and no hypothesis test runs before the pre-registered minimum sample.
* **No made-up numbers**: tests cover Yahoo and FRED outages for the MCP tools, the Fire TV API and the AI briefing.

---

## 📐 Mathematical Foundations & Methodology

Every tab in the application includes an embedded **"📐 How to read this tab · Math · HF Terms"** expander that details:
* Chart interpretation guidelines.
* Formal mathematical formulas rendered via LaTeX/MathJax (e.g., Continuous Log Return compounding, Sharpe/Sortino ratios, GMM log-likelihood, Ridge objective function with L2 shrinkage, Bollinger Bandwidth, ATR).
* Institutional hedge fund terminology (e.g., *Tear Sheet*, *High-Water Mark*, *Lookahead Bias*, *Gamma Squeeze*, *Order-Flow Imbalance*, *Capacity*, *PBO*).

The complete documentation is also compiled in [`docs/methodology.md`](docs/methodology.md).

---

## 🛠 Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Cloud Data Warehouse** | [GCP BigQuery](https://cloud.google.com/bigquery) (quant marts via google-cloud-bigquery) |
| **Frontend UI** | [Streamlit](https://streamlit.io/) (Dark financial theme, custom CSS layout) |
| **Data Visualization** | [Plotly](https://plotly.com/python/) (Interactive charts, dark theme presets) |
| **Market Data** | [yfinance](https://pypi.org/project/yfinance/) (Live real-time prices & fundamentals) |
| **Macro Data** | [FRED](https://fred.stlouisfed.org/) (BAA, AAA, T10Y2Y) via `fredapi` or the keyless `fredgraph.csv` endpoint; SEC EDGAR XBRL for fundamentals |
| **Machine Learning** | [scikit-learn](https://scikit-learn.org/) (Expanding-window Ridge Regression, GMM) |
| **Scientific Computing** | [NumPy](https://numpy.org/) & [Pandas](https://pandas.pydata.org/) |
| **AI Analyst Copilot** | [Google Gemini](https://aistudio.google.com/app/apikey) (`google-genai` SDK) or Amazon Bedrock (Converse API) |
| **Concurrency** | Python `concurrent.futures.ThreadPoolExecutor` |
| **Automation & CI/CD** | GitHub Actions: offline test suite on every PR, daily signal scan (`cron: '0 12 * * 1-5'`), one-way sync to the deploy mirror |
| **Containerization** | Docker multi-stage build (`python:3.11-slim`) |
| **Cloud Hosting** | Streamlit Community Cloud (dashboard), Amazon ECS Express Mode + ECR (MCP server), Google Cloud Run |
| **Voice & TV** | MCP Python SDK (FastMCP / Starlette), Alexa Skills Kit + APL, Expo + react-native-tvos (Fire TV) |

---

## ☁️ GCP BigQuery Quant Marts

Macro Pulse decouples live presentation from market-data ingestion with **BigQuery** marts in the GCP project (`GCP_PROJECT`, default `agentichackathon-506620`), dataset `macropulse`. Each live refresh overwrites the whole table:

* **Tables** (`src/bigquery_service.py`, via `google-cloud-bigquery`):
  * `macro_factors`: S&P 500, VIX, Treasury yields, credit spreads, and regime z-scores, partitioned by `date`.
  * `quant_signals`: ATR%, 20d realized vol, Bollinger bandwidth, squeeze detection, and composite scores across the watchlist.

### Enabling the marts
It is optional: with no GCP credentials the app runs on live yfinance/local and the sidebar shows **GCP BigQuery: Standby (local/fallback)**. On Cloud Run the attached service account is used (Application Default Credentials); locally, `gcloud auth application-default login` works. On Streamlit Cloud, add a service-account key with BigQuery Data Editor and Job User roles in **App → Settings → Secrets**:
```toml
[gcp_service_account]
type = "service_account"
project_id = "agentichackathon-506620"
private_key_id = "..."
private_key = "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n"
client_email = "...@agentichackathon-506620.iam.gserviceaccount.com"
token_uri = "https://oauth2.googleapis.com/token"
```
Once connected, the marts are written on each live refresh, and **"☁️ Load from BigQuery Mart"** reads pre-computed quant signals back. `src/aws_datalake.py` (S3) is kept but no longer used by the dashboard.


---

## 📋 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/sechan9999/macropulse-alexa-mcp.git
cd macropulse-alexa-mcp
```

### 2. Set up virtual environment
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Keys (Optional)
Core market data and technical signals function out of the box without any API keys. To enable optional institutional features, configure your keys:

Create `.streamlit/secrets.toml` or set environment variables:
```toml
# Google Gemini API key (enables the AI Analyst tab):
GEMINI_API_KEY = "your_google_gemini_api_key_here"

# FRED API key (free; strongly recommended on servers: the keyless fredgraph.csv fallback can hang from cloud hosts):
FRED_API_KEY = "your_fred_api_key_here"

# Optional Slack webhook URL for automated daily signals:
SLACK_WEBHOOK_URL = "https://hooks.slack.com/services/..."
```

### 5. Run the application
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## ☁️ Google Cloud Run Deployment

The application is containerized and ready for continuous deployment on Google Cloud Run:

```bash
# Deploy directly from source via Google Cloud CLI:
gcloud run deploy macro-pulse \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --port 8080 \
  --memory 2Gi
```

Alternatively, use the included PowerShell script for Windows:
```powershell
.\deploy_gcloud.ps1
```

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

*© 2026 OhMyCode LLC — Built for macro research and quantitative finance education. Informational only; not investment advice.*
