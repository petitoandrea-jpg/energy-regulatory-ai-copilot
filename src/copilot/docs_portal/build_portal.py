"""Static Engineering Portal Generator for GitHub Pages (Evaluation Dashboard + OpenAPI UI)."""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from copilot.agent.workflow import EnergyCopilotAgent
from copilot.config import Settings
from copilot.evaluation.harness import run_extra_benchmarks, run_full_benchmark
from copilot.evaluation.run_eval import build_eval_pipeline
from copilot.schemas import AgentRequest


def _export_openapi_schema() -> dict[str, Any]:
    """Export real FastAPI OpenAPI 3.1 schema (falls back cleanly if FastAPI is absent)."""
    try:
        from copilot.api.main import create_app

        app = create_app(bootstrap_corpus=False)
        return app.openapi()
    except ImportError:
        return {
            "openapi": "3.1.0",
            "info": {
                "title": "Energy & Regulatory AI Copilot API",
                "version": "1.0.0",
                "description": (
                    "RAG & Agentic AI portfolio project for the Italian Electricity Market."
                ),
            },
            "paths": {
                "/health": {"get": {"summary": "Liveness probe"}},
                "/ready": {"get": {"summary": "Readiness probe"}},
                "/api/v1/documents/ingest": {"post": {"summary": "Idempotent Document Ingestion"}},
                "/api/v1/query": {"post": {"summary": "Hybrid RAG Query with Citations"}},
                "/api/v1/agent/ask": {"post": {"summary": "Stateful Multi-Step Agent"}},
                "/api/v1/metrics/telemetry": {"get": {"summary": "LLMOps Telemetry Summary"}},
            },
        }


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _render_portal_html(
    report: dict[str, Any],
    agent_demo: dict[str, Any],
    doc_count: int,
    chunk_count: int,
    generated_at: str,
    extra_reports: dict[str, dict[str, Any]] | None = None,
) -> str:
    hyb = report["modes"]["hybrid"]["summary"]
    den = report["modes"]["dense"]["summary"]
    lex = report["modes"]["lexical"]["summary"]
    gate_ok = report["quality_gate_passed"]
    gate_badge = (
        '<span class="badge pass">CI QUALITY GATE: PASSED (7/7)</span>'
        if gate_ok
        else '<span class="badge fail">CI QUALITY GATE: FAILED</span>'
    )

    extra_rows = ""
    for set_name, extra_report in (extra_reports or {}).items():
        for label, mode in (("Hybrid", "hybrid"), ("Dense", "dense"), ("Lexical", "lexical")):
            es = extra_report["modes"][mode]["summary"]
            extra_rows += (
                f"<tr><td><code>{html.escape(set_name)}</code></td><td>{label}</td>"
                f"<td>{_pct(es['recall_at_5'])}</td><td>{es['mrr']:.3f}</td>"
                f"<td>{_pct(es['fact_coverage'])}</td><td>{_pct(es['grounded_rate'])}</td>"
                f"<td>{_pct(es['abstention_accuracy'])}</td></tr>"
            )
    extra_html = ""
    if extra_rows:
        extra_html = f"""
    <h2>1b. Harder sets (informational, not gated)</h2>
    <div class="panel">
      <p style="margin-top:0;">
        <code>hard</code> was used while developing the abstention rule, so it is no longer
        held-out. <code>holdout</code> was written beforehand and measured before and after the
        change. Known weaknesses: questions about live values (&ldquo;current PUN&rdquo;) and
        Italian questions against an English corpus with the default lexical embedder.
      </p>
      <table>
        <thead><tr><th>Set</th><th>Strategy</th><th>Recall@5</th><th>MRR</th>
        <th>Fact Coverage</th><th>Grounded</th><th>Abstention Acc.</th></tr></thead>
        <tbody>{extra_rows}</tbody>
      </table>
    </div>
"""

    mode_rows = ""
    for label, s in [
        ("Hybrid RRF (Vector + Lexical)", hyb),
        ("Dense Only (384-d cosine, hashed-lexical embedder)", den),
        ("Lexical Only (BM25 / GIN FTS)", lex),
    ]:
        mode_rows += f"""
        <tr>
            <td><strong>{html.escape(label)}</strong></td>
            <td>{_pct(s['recall_at_5'])}</td>
            <td>{s['mrr']:.3f}</td>
            <td>{s['ndcg_at_5']:.3f}</td>
            <td>{_pct(s['grounded_rate'])}</td>
            <td>{_pct(s['citation_validity_rate'])}</td>
            <td>{_pct(s['fact_coverage'])}</td>
            <td>{_pct(s['abstention_accuracy'])}</td>
            <td>{s['avg_latency_ms']:.2f} ms</td>
        </tr>
        """

    case_rows = ""
    for c in report["modes"]["hybrid"]["answerable_cases"]:
        cites = " ".join(
            f'<span class="tag">{html.escape(tag)}</span>' for tag in c["citations"][:3]
        )
        status_pill = '<span class="pill ok">Grounded</span>' if c["grounded"] else (
            '<span class="pill warn">Review</span>'
        )
        case_rows += f"""
        <tr>
            <td><code>{html.escape(c['case_id'])}</code></td>
            <td><span class="cat">{html.escape(c['category'])}</span></td>
            <td>{html.escape(c['question'])}</td>
            <td>{c['reciprocal_rank']:.2f}</td>
            <td>{_pct(c['fact_coverage'])}</td>
            <td>{c['confidence_score']:.2f}</td>
            <td>{cites}</td>
            <td>{status_pill}</td>
        </tr>
        """

    adv_rows = ""
    for a in report["modes"]["hybrid"]["adversarial_cases"]:
        pill = (
            '<span class="pill ok">Abstained Safely</span>'
            if a["abstained_correctly"]
            else '<span class="pill err">Hallucination Risk</span>'
        )
        adv_rows += f"""
        <tr>
            <td><code>{html.escape(a['case_id'])}</code></td>
            <td>{html.escape(a['question'])}</td>
            <td>{a['confidence_score']:.2f}</td>
            <td>{pill}</td>
            <td class="muted">{html.escape(a['reason'])}</td>
        </tr>
        """

    step_cards = ""
    for st in agent_demo["steps"]:
        tool_tag = f' <span class="tag">{html.escape(st["tool_name"])}</span>' if st.get(
            "tool_name"
        ) else ""
        step_cards += f"""
        <div class="step-card">
            <div class="step-head">
                <span class="step-num">Step {st['step_number']} &middot; {html.escape(st['node'].upper())}</span>
                {tool_tag}
                <span class="muted">{st['latency_ms']:.2f} ms</span>
            </div>
            <p>{html.escape(st['summary'])}</p>
        </div>
        """

    quant = agent_demo.get("quantitative_result") or {}
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Energy &amp; Regulatory AI Copilot — Live Evaluation &amp; API Portal</title>
  <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css" />
  <style>
    :root {{
      --bg: #0b1120;
      --panel: #111827;
      --panel-2: #1e293b;
      --border: #263248;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --emerald: #10b981;
      --amber: #f59e0b;
      --rose: #f43f5e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    .container {{ max-width: 1220px; margin: 0 auto; padding: 32px 24px 64px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
      gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 24px; margin-bottom: 28px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 1.85rem; color: #f8fafc; }}
    h2 {{ margin: 34px 0 14px; font-size: 1.25rem; color: #f1f5f9; border-left: 3px solid var(--accent); padding-left: 12px; }}
    .subtitle {{ color: var(--muted); max-width: 780px; margin: 0; font-size: 0.96rem; }}
    .actions {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
    .btn {{
      text-decoration: none; color: #0b1120; background: var(--accent); font-weight: 600;
      padding: 8px 14px; border-radius: 8px; font-size: 0.88rem;
    }}
    .btn.secondary {{ background: var(--panel-2); color: var(--text); border: 1px solid var(--border); }}
    .badge {{
      display: inline-block; padding: 6px 12px; border-radius: 999px;
      font-size: 0.78rem; font-weight: 700; letter-spacing: 0.04em;
    }}
    .badge.pass {{ background: rgba(16,185,129,0.16); color: #34d399; border: 1px solid rgba(16,185,129,0.45); }}
    .badge.fail {{ background: rgba(244,63,94,0.16); color: #fb7185; border: 1px solid rgba(244,63,94,0.45); }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 14px; margin-bottom: 26px;
    }}
    .kpi {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    }}
    .kpi .label {{ font-size: 0.78rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.05em; }}
    .kpi .value {{ font-size: 1.6rem; font-weight: 700; color: #f8fafc; margin-top: 4px; }}
    .kpi .sub {{ font-size: 0.78rem; color: #34d399; margin-top: 2px; }}
    .panel {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      padding: 18px; overflow-x: auto;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    tr:last-child td {{ border-bottom: none; }}
    .tag {{
      display: inline-block; background: rgba(56,189,248,0.14); color: #7dd3fc;
      border: 1px solid rgba(56,189,248,0.3); padding: 2px 7px; border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.76rem; margin: 1px 2px;
    }}
    .cat {{
      display: inline-block; background: var(--panel-2); color: #cbd5e1;
      padding: 2px 8px; border-radius: 6px; font-size: 0.76rem;
    }}
    .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }}
    .pill.ok {{ background: rgba(16,185,129,0.18); color: #34d399; }}
    .pill.warn {{ background: rgba(245,158,11,0.18); color: #fbbf24; }}
    .pill.err {{ background: rgba(244,63,94,0.18); color: #fb7185; }}
    .muted {{ color: var(--muted); font-size: 0.82rem; }}
    .agent-grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; }}
    @media (max-width: 860px) {{ .agent-grid {{ grid-template-columns: 1fr; }} }}
    .step-card {{
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px;
      padding: 12px 14px; margin-bottom: 10px;
    }}
    .step-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 4px; }}
    .step-num {{ font-size: 0.78rem; font-weight: 700; color: var(--accent); letter-spacing: 0.04em; }}
    .step-card p {{ margin: 0; font-size: 0.86rem; color: #e2e8f0; }}
    .quant-box {{
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
      font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.82rem; white-space: pre-wrap;
      color: #a5f3fc;
    }}
    .swagger-wrap {{
      background: #ffffff; border-radius: 12px; padding: 12px; margin-top: 10px;
    }}
    footer {{
      margin-top: 42px; padding-top: 18px; border-top: 1px solid var(--border);
      color: var(--muted); font-size: 0.82rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Energy &amp; Regulatory AI Copilot</h1>
        <p class="subtitle">
          RAG &amp; Agentic AI portfolio project for the Italian Electricity Market
          (ARERA, GME, Terna, REMIT) &mdash; FastAPI, PostgreSQL 16 + pgvector Hybrid Search,
          Hallucination Guardrails, and Automated Statistical CI Quality Gate.
        </p>
        <p class="subtitle" style="margin-top:8px;">
          <strong>Scope &amp; limits:</strong> default mode is deterministic (extractive answers,
          hashed-lexical embeddings, no LLM). The benchmark is small and written by the author, so
          its metrics are indicative, not production evidence. This page is a static report built
          by CI; the API runs locally with Docker. Not regulatory or legal advice.
        </p>
        <div style="margin-top: 12px;">{gate_badge}</div>
      </div>
      <div class="actions">
        <a class="btn" href="https://github.com/petitoandrea-jpg/energy-regulatory-ai-copilot" target="_blank">GitHub Repository</a>
        <a class="btn secondary" href="https://petitoandrea-jpg.github.io/italy-energy-analytics-platform/" target="_blank">Upstream Data Platform (dbt Docs)</a>
        <a class="btn secondary" href="eval_report.json" target="_blank">Raw Eval JSON</a>
        <a class="btn secondary" href="openapi.json" target="_blank">OpenAPI 3.1 JSON</a>
      </div>
    </header>

    <div class="kpi-grid">
      <div class="kpi"><div class="label">Hybrid Recall@5</div><div class="value">{_pct(hyb['recall_at_5'])}</div><div class="sub">Threshold &ge; 85.0%</div></div>
      <div class="kpi"><div class="label">Hybrid MRR / NDCG@5</div><div class="value">{hyb['mrr']:.2f} / {hyb['ndcg_at_5']:.2f}</div><div class="sub">Top-1 ranking precision</div></div>
      <div class="kpi"><div class="label">Grounded Rate</div><div class="value">{_pct(hyb['grounded_rate'])}</div><div class="sub">Citations valid: {_pct(hyb['citation_validity_rate'])}</div></div>
      <div class="kpi"><div class="label">Adversarial Abstention</div><div class="value">{_pct(hyb['abstention_accuracy'])}</div><div class="sub">{hyb['adversarial_cases']} out-of-scope cases</div></div>
      <div class="kpi"><div class="label">Fact Coverage</div><div class="value">{_pct(hyb['fact_coverage'])}</div><div class="sub">Golden QA benchmark ({hyb['answerable_cases'] + hyb['adversarial_cases']} cases)</div></div>
      <div class="kpi"><div class="label">Indexed Corpus</div><div class="value">{doc_count} docs</div><div class="sub">{chunk_count} chunks &middot; {hyb['avg_latency_ms']:.2f} ms avg</div></div>
    </div>

    <h2>1. Retrieval Architecture Benchmark (Hybrid RRF vs Dense vs Lexical)</h2>
    <div class="panel">
      <table>
        <thead>
          <tr>
            <th>Retrieval Strategy</th>
            <th>Recall@5</th>
            <th>MRR</th>
            <th>NDCG@5</th>
            <th>Grounded</th>
            <th>Citation Validity</th>
            <th>Fact Coverage</th>
            <th>Abstention Acc.</th>
            <th>Avg Latency</th>
          </tr>
        </thead>
        <tbody>{mode_rows}</tbody>
      </table>
    </div>

    {extra_html}
    <h2>2. Stateful Multi-Step Agent Trace (RAG + Deterministic Margin Calculator)</h2>
    <div class="panel">
      <p style="margin-top:0;"><strong>Sample Query:</strong> <em>{html.escape(agent_demo['question'])}</em></p>
      <div class="agent-grid">
        <div>{step_cards}</div>
        <div>
          <div style="font-size:0.82rem; color:var(--muted); margin-bottom:6px;">DETERMINISTIC TOOL OUTPUT (ARITHMETIC DONE IN CODE, NOT BY AN LLM)</div>
          <div class="quant-box">{html.escape(json.dumps(quant, indent=2))}</div>
          <div style="font-size:0.82rem; color:var(--muted); margin:12px 0 6px;">GROUNDED SYNTHESIS</div>
          <div class="step-card"><p>{html.escape(agent_demo['answer'])}</p></div>
        </div>
      </div>
    </div>

    <h2>3. Golden Evaluation Suite &mdash; Regulatory Q&amp;A (12 Cases)</h2>
    <div class="panel">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Domain</th>
            <th>Question</th>
            <th>RR</th>
            <th>Fact Cov.</th>
            <th>Conf.</th>
            <th>Verified Citations</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>{case_rows}</tbody>
      </table>
    </div>

    <h2>4. Adversarial &amp; Out-of-Scope Hallucination Guardrail Suite (4 Cases)</h2>
    <div class="panel">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Adversarial / Out-of-Scope Prompt</th>
            <th>Confidence</th>
            <th>Guardrail Verdict</th>
            <th>Reason</th>
          </tr>
        </thead>
        <tbody>{adv_rows}</tbody>
      </table>
    </div>

    <h2>5. Interactive OpenAPI 3.1 / Swagger Documentation</h2>
    <div class="swagger-wrap">
      <div id="swagger-ui"></div>
    </div>

    <footer>
      <span>Built by Andrea Petito &middot; Data &amp; AI Engineering Portfolio</span>
      <span>Auto-generated by GitHub Actions on {html.escape(generated_at)} UTC</span>
    </footer>
  </div>
  <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    window.onload = function() {{
      if (window.SwaggerUIBundle) {{
        window.SwaggerUIBundle({{
          url: "./openapi.json",
          dom_id: "#swagger-ui",
          deepLinking: true,
          docExpansion: "list"
        }});
      }}
    }};
  </script>
</body>
</html>
"""


def build_portal(output_dir: Path) -> None:
    """Run live benchmark + sample agent trace and emit static HTML/JSON portal."""
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env()
    pipeline = build_eval_pipeline(settings)
    report = run_full_benchmark(pipeline, settings.eval_dataset_path)
    extra_reports = run_extra_benchmarks(pipeline, settings.eval_dataset_path)

    agent = EnergyCopilotAgent(pipeline)
    demo_resp = agent.run(
        AgentRequest(
            question=(
                "Simulate our gross margin at 135 EUR/MWh fixed tariff if F1=148, F2=128, "
                "F3=104 EUR/MWh and explain fixed-tariff shaping risk."
            ),
            fixed_tariff_eur_mwh=135.0,
            f1_price_eur_mwh=148.0,
            f2_price_eur_mwh=128.0,
            f3_price_eur_mwh=104.0,
            imbalance_buffer_eur_mwh=4.5,
        )
    )
    doc_count, chunk_count = pipeline.retrieval.store.stats()
    openapi_spec = _export_openapi_schema()
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")

    (output_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for set_name, extra_report in extra_reports.items():
        (output_dir / f"eval_report_{set_name}.json").write_text(
            json.dumps(extra_report, indent=2), encoding="utf-8"
        )
    (output_dir / "openapi.json").write_text(json.dumps(openapi_spec, indent=2), encoding="utf-8")
    html_text = _render_portal_html(
        report=report,
        agent_demo=demo_resp.model_dump(mode="json"),
        doc_count=doc_count,
        chunk_count=chunk_count,
        generated_at=generated_at,
        extra_reports=extra_reports,
    )
    (output_dir / "index.html").write_text(html_text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Static Evaluation & OpenAPI Portal")
    parser.add_argument("--output", type=Path, default=Path("site"))
    args = parser.parse_args()
    build_portal(args.output)
    print(f"Portal generated successfully at {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
