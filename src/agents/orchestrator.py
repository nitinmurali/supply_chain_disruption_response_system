"""Orchestrator — coordinates the three agents in sequence."""

from __future__ import annotations

import time
from typing import Callable

from src.models.schemas import DisruptionReport
from src.rag.vector_store import VectorStore
from src.agents import logistics_analyst, mitigation_agent, customer_success


def run(
    disruption: str,
    vector_store: VectorStore,
    max_sample_emails: int = 5,
    use_llm_for_critical: bool = True,
    on_step: Callable[[str], None] | None = None,
) -> DisruptionReport:
    """Run the full disruption-response pipeline.

    Pipeline:
      1. Logistics Analyst Agent — parse disruption, retrieve affected orders,
         classify severity.
      2. Mitigation Agent — decide per-order actions (delay / reroute / cancel).
      3. Customer Success Agent — draft sample customer emails.

    Args:
        disruption: Natural-language disruption description.
        vector_store: Initialised VectorStore instance.
        max_sample_emails: How many sample emails to generate.
        use_llm_for_critical: Whether to use LLM for critical-order decisions.
        on_step: Optional callback invoked with a progress message after each step.

    Returns:
        A fully populated DisruptionReport.
    """
    log: list[str] = []

    def _log(msg: str) -> None:
        log.append(msg)
        if on_step:
            on_step(msg)
        print(f"[Orchestrator] {msg}")

    # ── Step 1: Logistics Analysis ──────────────────────────────────────
    _log("Step 1/3 — Logistics Analyst Agent: parsing disruption and retrieving affected orders …")
    t0 = time.time()
    logistics = logistics_analyst.run(disruption, vector_store)
    _log(
        f"  → Found {logistics.total_affected_orders} affected orders in "
        f"{time.time() - t0:.1f}s. Severity: {logistics.severity_breakdown}"
    )

    if logistics.total_affected_orders == 0:
        _log("No orders affected — pipeline complete.")
        from src.models.schemas import MitigationPlan, CustomerCommunicationPlan

        return DisruptionReport(
            disruption_input=disruption,
            logistics_analysis=logistics,
            mitigation_plan=MitigationPlan(
                total_orders_processed=0, decisions=[], plan_notes="No affected orders."
            ),
            customer_communications=CustomerCommunicationPlan(
                total_emails_drafted=0, sample_emails=[], communication_notes="No affected orders."
            ),
            execution_log=log,
        )

    # ── Step 2: Mitigation ──────────────────────────────────────────────
    _log("Step 2/3 — Mitigation Agent: determining per-order actions …")
    t1 = time.time()
    mitigation = mitigation_agent.run(
        logistics,
        disruption,
        use_llm_for_critical=use_llm_for_critical,
    )
    _log(
        f"  → Processed {mitigation.total_orders_processed} orders in "
        f"{time.time() - t1:.1f}s. Actions: {mitigation.action_summary}"
    )

    # ── Step 3: Customer Communications ─────────────────────────────────
    _log("Step 3/3 — Customer Success Agent: drafting sample emails …")
    t2 = time.time()
    comms = customer_success.run(
        mitigation,
        disruption_summary=logistics.disruption_summary,
        max_emails=max_sample_emails,
    )
    _log(f"  → Drafted {comms.total_emails_drafted} emails in {time.time() - t2:.1f}s.")

    _log("Pipeline complete.")

    return DisruptionReport(
        disruption_input=disruption,
        logistics_analysis=logistics,
        mitigation_plan=mitigation,
        customer_communications=comms,
        execution_log=log,
    )
