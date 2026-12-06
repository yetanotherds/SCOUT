# SCOUT — VIX Forecasts and Concepts from Personal-Finance Forums

An interactive dashboard for the SCOUT method (Sentence-level COncept-guided
Uncertainty Tracker): it turns personal-finance-forum discourse (Reddit
r/personalfinance, StackExchange Personal Finance, Bogleheads) into short-horizon
VIX forecasts and, because its concepts are interpretable, reads the uncertainty
signal directly off the model's own learned topics.

The app shows:

1. **VIX and window-averaged forecasts over time** — actual VIX with each model's
   forecast averaged over a chosen decision window (D1-D4 short term, D5-D9 week
   ahead, or D10-D14 two weeks ahead) overlaid: SCOUT and SCOUT+EPU, the
   unsupervised topic models (TextualFactors, BERTopic), the tuned GDCM, news-based
   EPU alone, and a no-text baseline, with market-stress incidents marked.
2. **SCOUT concepts** — for the evaluation vintage of the selected event, which
   personal-finance topics' share-of-voice rises or falls ahead of higher
   uncertainty (correlation with the forward VIX window SCOUT is guided on), how the
   mix moves through the year, and exemplar sentences.
3. **Household worry themes** — a model-independent cross-check.

The SCOUT concept model follows the event you pick in the main panel. Under the R3
separated protocol each concept vintage is identified by its evaluation year E
(2020-2026): the concepts are frozen on 2018 to E-2 and applied forward to year E.

Numbers are from the R3 separated-protocol run (`export_R3`), eval years 2020-2026,
all methods at K=20 concepts.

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

- `data/concepts/stats_<E>.parquet` — daily concept share-of-voice and the
  forward-VIX target (used for the concept-VIX correlations and daily
  share-of-voice), one file per evaluation vintage E, 2020-2026.
- `data/concepts/text_<E>.parquet` — a text sample per vintage, used to derive
  concept keywords and exemplar sentences.
- `data/forecasts/<method>__<arch>.parquet` — consolidated D1-D14 forecast paths per
  method and forecaster (NBEATSx, NHITS); the app averages them over the chosen
  decision window.
- `data/worry_themes/` — daily worry-theme shares, the event list, and exemplars.
