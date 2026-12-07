"""Deterministic quantitative and regulatory tools invoked by the EnergyCopilotAgent."""

from __future__ import annotations

from datetime import datetime
from typing import Any

DEFAULT_ARERA_WEIGHTS = {"F1": 0.36, "F2": 0.28, "F3": 0.36}

ITALIAN_FIXED_HOLIDAYS = frozenset(
    {
        (1, 1),
        (1, 6),
        (4, 25),
        (5, 1),
        (6, 2),
        (8, 15),
        (11, 1),
        (12, 8),
        (12, 25),
        (12, 26),
    }
)


def classify_arera_band(
    local_iso_timestamp: str,
    is_public_holiday: bool = False,
) -> dict[str, Any]:
    """Deterministically classify an Italy (Europe/Rome) local timestamp into F1, F2, or F3."""
    dt = datetime.fromisoformat(local_iso_timestamp)
    weekday = dt.weekday()
    hour = dt.hour
    auto_holiday = (dt.month, dt.day) in ITALIAN_FIXED_HOLIDAYS
    holiday = is_public_holiday or auto_holiday

    if holiday or weekday == 6:
        band = "F3"
        rule = "Sunday or Italian national public holiday (00:00-24:00)"
    elif weekday == 5:
        if 7 <= hour < 23:
            band = "F2"
            rule = "Saturday intermediate hours (07:00-23:00)"
        else:
            band = "F3"
            rule = "Saturday off-peak hours (00:00-07:00 or 23:00-24:00)"
    else:
        if 8 <= hour < 19:
            band = "F1"
            rule = "Weekday peak hours (Mon-Fri 08:00-19:00)"
        elif hour == 7 or 19 <= hour < 23:
            band = "F2"
            rule = "Weekday intermediate hours (Mon-Fri 07:00-08:00, 19:00-23:00)"
        else:
            band = "F3"
            rule = "Weekday off-peak hours (Mon-Fri 00:00-07:00, 23:00-24:00)"

    return {
        "local_timestamp": dt.isoformat(),
        "weekday": dt.strftime("%A"),
        "hour": hour,
        "is_public_holiday": holiday,
        "arera_band": band,
        "bioraria_band": "F1" if band == "F1" else "F23",
        "rule_applied": rule,
    }


def calculate_retailer_margin(
    fixed_tariff_eur_mwh: float,
    f1_price_eur_mwh: float,
    f2_price_eur_mwh: float,
    f3_price_eur_mwh: float,
    imbalance_buffer_eur_mwh: float = 4.5,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute weighted wholesale procurement cost, break-even tariff, and gross margin."""
    w = weights or DEFAULT_ARERA_WEIGHTS
    weight_sum = w["F1"] + w["F2"] + w["F3"]
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"ARERA band weights must sum to 1.0 (got {weight_sum:.4f})")

    weighted_procurement = (
        w["F1"] * f1_price_eur_mwh
        + w["F2"] * f2_price_eur_mwh
        + w["F3"] * f3_price_eur_mwh
    )
    break_even_tariff = weighted_procurement + imbalance_buffer_eur_mwh
    gross_margin = fixed_tariff_eur_mwh - break_even_tariff
    margin_pct = (gross_margin / fixed_tariff_eur_mwh) * 100.0 if fixed_tariff_eur_mwh else 0.0

    if gross_margin < 0:
        risk_status = "CRITICAL_NEGATIVE_MARGIN"
    elif gross_margin < 8.0:
        risk_status = "MARGIN_COMPRESSION_WARNING"
    else:
        risk_status = "HEALTHY_MARGIN"

    return {
        "fixed_tariff_eur_mwh": round(fixed_tariff_eur_mwh, 2),
        "weighted_procurement_eur_mwh": round(weighted_procurement, 2),
        "imbalance_buffer_eur_mwh": round(imbalance_buffer_eur_mwh, 2),
        "break_even_tariff_eur_mwh": round(break_even_tariff, 2),
        "gross_margin_eur_mwh": round(gross_margin, 2),
        "gross_margin_pct": round(margin_pct, 2),
        "risk_status": risk_status,
        "band_weights": w,
    }
