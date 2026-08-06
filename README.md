# SCOUT — VIX Forecasts and Concepts from Personal-Finance Forums

An interactive dashboard for the SCOUT method (Sentence-level COncept-guided
Uncertainty Tracker): it turns personal-finance-forum discourse (Reddit
r/personalfinance, StackExchange Personal Finance, Bogleheads) into short-horizon
VIX forecasts and, because its concepts are interpretable, reads the uncertainty
signal directly off the model's own learned topics.

The app shows:

1. **VIX and D7 forecasts over time** — actual VIX with each model's 7-day-ahead
   forecast overlaid (SCOUT+EPU, text benchmarks, EPU-only, and a no-text
   baseline), with market-stress incidents marked.
2. **SCOUT concepts** — for the year of the selected event, which personal-finance
   topics' share-of-voice rises or falls ahead of higher uncertainty (correlation
   with the forward VIX window SCOUT is guided on), how the mix moves through the
   year, and exemplar sentences.
3. **Household worry themes** — a model-independent cross-check.

The SCOUT concept model follows the event you pick in the main panel. Concepts are
re-learned each year, so a concept set belongs to its training year; 2026 events
fall back to the latest complete model (2025), the last year with a defined
forward-VIX target.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository (the app entry point is `app.py`).
2. On https://share.streamlit.io, create a new app pointing at the repo,
   branch `main`, and main file `app.py`.

## Data

Everything the app needs is bundled under `data/` (about 20 MB), so the app is
fully self-contained and reads no external services:

- `data/concepts/stats_<year>.parquet` — per-sentence concept assignments and the
  forward-VIX target (full rows; used for the concept-VIX correlations and daily
  share-of-voice), 2019-2025.
- `data/concepts/text_<year>.parquet` — a text sample per year, used to derive
  concept keywords and exemplar sentences.
- `data/forecasts/<method>__<arch>.parquet` — consolidated D1-D14 forecasts per
  method and forecaster (NBEATSx, NHITS).
- `data/worry_themes/` — daily worry-theme shares, the event list, and exemplars.
