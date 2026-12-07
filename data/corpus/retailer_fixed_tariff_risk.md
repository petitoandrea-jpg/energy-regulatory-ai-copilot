---
doc_id: retailer_fixed_tariff_risk
title: Energy Retailer Fixed-Tariff Pricing Risk and Margin Simulation
source_authority: Retail Energy Risk Framework
category: risk_management
effective_date: 2025-02-01
language: en
---

# Energy Retailer Fixed-Tariff Pricing Risk and Margin Simulation

Italian energy retailers selling electricity to residential and SME customers offer either **indexed tariffs** (`PUN Index GME + commercial spread`) or **fixed-price tariffs** (e.g., `135 EUR/MWh` energy component locked for 12 to 24 months). Fixed-price contracts expose the retailer to substantial wholesale procurement and shaping risks.

## Gross Margin Formula and Weighted Procurement Cost
A retailer's unit energy gross margin (`EUR/MWh`) is computed as:
`Gross Margin = Fixed Selling Tariff - Weighted Procurement Cost - Shaping & Imbalance Buffer`

For a customer portfolio with consumption weights across ARERA bands (`w_F1`, `w_F2`, `w_F3` where `w_F1 + w_F2 + w_F3 = 1`), the weighted wholesale procurement cost is:
`Weighted Procurement Cost = (w_F1 * P_F1) + (w_F2 * P_F2) + (w_F3 * P_F3)`

The **break-even fixed tariff** equals `Weighted Procurement Cost + Imbalance & Risk Buffer`. If wholesale prices surge due to gas shocks or heatwaves while the selling price is capped, the retailer suffers **margin compression** or negative gross margins.

## Shaping Risk and Hedging Instruments
Standard baseload financial futures on EEX or IDEX hedge average monthly prices (`F0`), leaving the retailer exposed to **profile shaping risk** — the difference between a customer's actual hourly load (heavily concentrated in expensive F1 and evening ramp hours) and a flat baseload delivery profile. Prudent retailers combine baseload/peakload forward hedges with dynamic pricing buffers calibrated to 30-day rolling spot volatility.
