"""Tests for deterministic ARERA & retailer margin tools and stateful agent graph."""

from __future__ import annotations

from copilot.agent.tools import calculate_retailer_margin, classify_arera_band
from copilot.agent.workflow import EnergyCopilotAgent
from copilot.config import Settings
from copilot.evaluation.run_eval import build_eval_pipeline
from copilot.schemas import AgentRequest


def test_arera_band_classification_weekday_saturday_holiday() -> None:
    # Tuesday 10:00 -> F1
    res_f1 = classify_arera_band("2026-11-10T10:00:00")
    assert res_f1["arera_band"] == "F1"
    assert res_f1["bioraria_band"] == "F1"

    # Saturday 14:00 -> F2
    res_f2 = classify_arera_band("2026-11-14T14:00:00")
    assert res_f2["arera_band"] == "F2"
    assert res_f2["bioraria_band"] == "F23"

    # Dec 8 (Immacolata, Italian national holiday) 10:00 -> F3
    res_hol = classify_arera_band("2026-12-08T10:00:00")
    assert res_hol["arera_band"] == "F3"
    assert res_hol["is_public_holiday"] is True


def test_retailer_margin_calculation_precision() -> None:
    res = calculate_retailer_margin(
        fixed_tariff_eur_mwh=135.0,
        f1_price_eur_mwh=148.0,
        f2_price_eur_mwh=128.0,
        f3_price_eur_mwh=104.0,
        imbalance_buffer_eur_mwh=4.5,
    )
    assert res["weighted_procurement_eur_mwh"] == 126.56
    assert res["break_even_tariff_eur_mwh"] == 131.06
    assert res["gross_margin_eur_mwh"] == 3.94
    assert res["risk_status"] == "MARGIN_COMPRESSION_WARNING"


def test_agent_executes_multistep_margin_workflow() -> None:
    pipeline = build_eval_pipeline(Settings.from_env())
    agent = EnergyCopilotAgent(pipeline)
    resp = agent.run(
        AgentRequest(
            question=(
                "Simulate our fixed-tariff gross margin and explain shaping risk for retailers."
            ),
            fixed_tariff_eur_mwh=135.0,
            f1_price_eur_mwh=148.0,
            f2_price_eur_mwh=128.0,
            f3_price_eur_mwh=104.0,
        )
    )
    assert resp.intent == "retailer_margin_simulation_and_regulation"
    assert resp.grounded is True
    assert resp.abstained is False
    assert resp.quantitative_result is not None
    assert resp.quantitative_result["gross_margin_eur_mwh"] == 3.94
    assert len(resp.steps) == 5
    expected_nodes = ["plan", "tool_call", "tool_call", "verify", "synthesize"]
    assert [s.node for s in resp.steps] == expected_nodes
