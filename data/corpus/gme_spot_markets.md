---
doc_id: gme_spot_markets
title: GME Italian Power Exchange Spot Markets (MGP, MI, MSD)
source_authority: GME (Gestore dei Mercati Energetici)
category: market_rules
effective_date: 2025-01-01
language: en
---

# GME Italian Power Exchange Spot Markets (MGP, MI, MSD)

The Italian wholesale electricity spot market (`Mercato a Pronti dell'Energia`, MPE) is operated by Gestore dei Mercati Energetici (GME) and organized into sequential clearing venues linked to European market coupling.

## Day-Ahead Market (MGP - Mercato del Giorno Prima)
The MGP hosts the majority of physical electricity trading in Italy. Market participants submit hourly supply offers and demand bids for delivery on the following day (`D+1`). The MGP gate closes at **12:00 CET** on day `D-1`, synchronized with the European Single Day-Ahead Coupling (SDAC) EUPHEMIA algorithm. Clearing follows a **System Marginal Price (SMP)** merit-order mechanism: bids are stacked by increasing marginal cost, and the last accepted generation unit sets the uniform zonal clearing price.

## Intraday Market (MI - Mercato Infragiornaliero)
Following MGP clearing, participants adjust commercial schedules through continuous trading (**MI-XBID**, integrated with European Single Intraday Coupling SIDC) and three Complementary Regional Intraday Auctions (**CRIDA**: MI-A1, MI-A2, MI-A3). Intraday trading allows renewable producers to correct wind and solar forecast errors before delivery.

## Technical Price Limits
Under European SDAC harmonization rules, harmonized day-ahead clearing price boundaries are set between a floor of **-500 EUR/MWh** and a cap of **+4,000 EUR/MWh** (with automatic adjustment rules triggered during extreme scarcity). Negative prices occur rarely in Italy compared to Germany due to high gas-fired marginal generation, though southern zones occasionally approach zero during spring solar peaks.
