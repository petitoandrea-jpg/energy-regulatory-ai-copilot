---
doc_id: volatility_and_anomaly_detection
title: Quantitative Market Surveillance, Rolling Volatility, and Z-Score Anomalies
source_authority: Italy Energy Analytics Platform (dbt Marts Spec)
category: analytics
effective_date: 2026-01-01
language: en
---

# Quantitative Market Surveillance, Rolling Volatility, and Z-Score Anomalies

Modern energy analytics platforms combine regulatory context with quantitative SQL models to monitor wholesale price risk and detect abnormal market regimes in near real time.

## Statistical Anomaly Detection via Rolling Z-Score
In the upstream `italy-energy-analytics-platform` Star Schema (`fct_hourly_energy_market` and `mart_daily_pricing_risk`), daily price anomalies are flagged using a **30-day rolling baseline**:
- **Rolling Volatility:** Computed via SQL Window Functions as the 7-day and 30-day rolling sample standard deviation (`STDDEV_SAMP`) of daily average spot prices (`EUR/MWh`).
- **Z-Score Formula:** `Z = (Daily_Price - Rolling_30d_Mean) / Rolling_30d_StdDev`.
- **Anomaly Flag Threshold:** Any trading day where `|Z-score| >= 2.0` is flagged as a statistically anomalous price regime (approximately the 5% extreme tails under a normal baseline), triggering review for forced thermal outages, extreme weather shocks, or gas supply disruptions.

## Upstream Data Quality & Incremental Lookback
Because GME and Terna publish preliminary figures that can undergo late revisions, the analytical fact table uses an incremental `delete+insert` strategy with a **48-hour lookback window** and automated dbt tests enforcing hourly timestamp continuity, non-negative renewable shares (`0% to 100%`), and SDAC technical price limits (`-500` to `+4,000 EUR/MWh`).
