---
doc_id: arera_time_bands
title: Italian ARERA Electricity Time-of-Use Bands (F1, F2, F3)
source_authority: ARERA (Delibera 181/06 & TIV)
category: regulation
effective_date: 2025-01-01
language: en
---

# Italian ARERA Time-of-Use Bands (F1, F2, F3)

The Italian Regulatory Authority for Energy, Networks and Environment (ARERA) defines three standard electricity time-of-use bands (`fasce orarie`) in `Europe/Rome` local time to reflect hourly demand profiles and wholesale procurement costs.

## Exact Schedule of Time Bands
- **F1 (Peak Hours / Ore di Punta):** Monday through Friday from **08:00 to 19:00** (`08:00 <= hour < 19:00`), excluding Italian national public holidays. F1 historically carries the highest industrial demand and wholesale spot prices.
- **F2 (Intermediate Hours / Ore Intermedie):** Monday through Friday from **07:00 to 08:00** and from **19:00 to 23:00**, plus **Saturday from 07:00 to 23:00**, excluding national public holidays.
- **F3 (Off-Peak Hours / Ore Fuori Punta):** Monday through Saturday from **00:00 to 07:00** and from **23:00 to 24:00**, plus **all day (00:00 to 24:00) on Sundays and Italian national public holidays**.

## Composite Bands and DST Handling
Commercial offers often group F2 and F3 into a single off-peak bucket called **F23** (bioraria tariff: F1 vs F23) or apply a flat **F0** (monoraria) rate across all 24 hours. Because Italian billing follows `Europe/Rome` local wall-clock time, data engineering pipelines must store canonical timestamps in UTC and convert to `Europe/Rome` before assigning F1, F2, or F3 labels to remain safe across March (23-hour) and October (25-hour) Daylight Saving Time transitions.

## National Public Holidays Treated as F3
New Year's Day (1 Jan), Epiphany (6 Jan), Easter Monday, Liberation Day (25 Apr), Labour Day (1 May), Republic Day (2 Jun), Assumption Day (15 Aug), All Saints' Day (1 Nov), Immaculate Conception (8 Dec), Christmas Day (25 Dec), and Saint Stephen's Day (26 Dec) are classified entirely as **F3**.
