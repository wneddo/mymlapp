# C-Store Shopper Segments — Mountain West

Streamlit app (Dockerized) exploring the shopper segments produced by an
unsupervised machine-learning model built in Databricks on 8,013,141
convenience-store shoppers (Oct 2024 - Sep 2026).

## Model

- **X (features):** 51 columns per shopper's sampled visit - basket
  attributes, store context, ZIP/PUMA area demographics (Sprint 4 API
  features) and store operations (Challenge 4/5 store features) - saved
  as `challenge6_x_table` + `challenge6_store_features` in Unity Catalog.
- **Y (target):** segment 0/1/2. Breiman random-forest proximities + Ward
  clustering on a 30,000-shopper sample, scaled to all 8M shoppers with a
  distilled Spark RandomForestClassifier (`customer_segments_4tb`).
- **Connection approach (1 - export model file):** the Spark model cannot
  ship as a pickle, so a 300-tree sklearn random forest was distilled
  from the scored sample and bundled as `model.pkl` (100% holdout
  accuracy reproducing the Spark model's labels). The app loads it
  locally - no Databricks connection needed at runtime.

## Insight

The model separated shoppers mainly by *where and in what kind of store*
they shop - geography and area demographics, not basket behavior:

- **Segment 0 - Southwest Metro Value Shoppers** (8.6%): NV/AZ, lower-income
  areas, the busiest stores of any segment (125K unique shoppers vs 65K
  typical), heaviest paid-services reliance (21% of lines vs 4%), debit-heavy.
- **Segment 1 - Colorado Affluent Quick-Stops** (7.2%): 100% Colorado, the
  richest areas of any segment ($102K household income, 3% vacancy, 8%
  poverty) and the oldest-skewing communities (% over 21 = 79.7 vs 74.4).
- **Segment 2 - Mainstream Mountain-West Regulars** (84.2%): all 8 states,
  younger communities, quieter store areas, most credit-leaning mix (63%).

Business recommendations per segment are in the app's Insights tab.

## Run

```bash
docker compose up
```
then open http://localhost:8501 - or without Docker:
```bash
pip install -r requirements.txt
streamlit run streamlit.py
```

## Files

| File | Purpose |
| --- | --- |
| streamlit.py | The Streamlit app |
| model.pkl | Distilled sklearn model (Approach 1) |
| segment_sample.csv | Stratified scored sample (18,263 shoppers x 60 cols) |
| Dockerfile / docker-compose.yaml | Containerized deployment |
| pyproject.toml / requirements.txt | Dependencies |
| notebook.html | Databricks notebook export |
