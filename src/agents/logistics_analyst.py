"""Logistics Analyst Agent — identifies affected orders and quantifies severity."""

from __future__ import annotations

from src.models.schemas import (
    AffectedOrder,
    LogisticsAnalysis,
    SeverityLevel,
)
from src.rag.vector_store import VectorStore
from src.agents.llm_helper import call_llm_json


# ---------------------------------------------------------------------------
# Prompt for the LLM to parse the disruption into structured parameters
# ---------------------------------------------------------------------------

_PARSE_SYSTEM = """\
You are a supply-chain logistics expert. Given a natural-language disruption
description, extract structured information so we can query an order database.

Return a JSON object with EXACTLY these keys:
{
  "affected_region_cities": ["list of city names, lowercase"],
  "affected_region_states": ["list of 2-letter state codes, lowercase"],
  "estimated_delay_days": <integer>,
  "disruption_summary": "<one-sentence summary>",
  "search_query": "<a short semantic search query to find affected orders>"
}

If the disruption mentions Sao Paulo, include both the city "sao paulo" and the
state "sp".  Be generous in interpreting which regions are affected.
Only output valid JSON with no markdown fences.
"""


def _parse_disruption(description: str) -> dict:
    """Use the LLM to extract structured disruption parameters."""
    return call_llm_json(
        system_prompt=_PARSE_SYSTEM,
        user_prompt=f"Disruption description:\n{description}",
    )


# ---------------------------------------------------------------------------
# Deterministic severity classification
# ---------------------------------------------------------------------------

def _classify_severity(
    weight_g: float,
    freight_value: float,
    sla_days: int,
    delay_days: int,
    is_heavy_bulky: bool,
) -> SeverityLevel:
    """Deterministic rule-based severity classification.

    Rules (applied in order):
      - CRITICAL: SLA already tight (≤3 days remaining after delay) AND heavy/bulky
      - HIGH: delay exceeds 50% of original SLA OR weight > 10 kg
      - MEDIUM: delay exceeds 30% of SLA OR freight > R$50
      - LOW: everything else
    """
    remaining = max(sla_days - delay_days, 0)

    if remaining <= 3 and is_heavy_bulky:
        return SeverityLevel.CRITICAL
    if sla_days > 0 and delay_days / sla_days > 0.5:
        return SeverityLevel.HIGH
    if weight_g > 10_000:
        return SeverityLevel.HIGH
    if sla_days > 0 and delay_days / sla_days > 0.3:
        return SeverityLevel.MEDIUM
    if freight_value > 50:
        return SeverityLevel.MEDIUM
    return SeverityLevel.LOW


# ---------------------------------------------------------------------------
# Main agent entry point
# ---------------------------------------------------------------------------

def run(disruption: str, vector_store: VectorStore) -> LogisticsAnalysis:
    """Analyse a disruption and return a LogisticsAnalysis report.

    Steps:
      1. Use the LLM to parse the disruption into queryable parameters.
      2. Query the vector store with hybrid search (semantic + metadata filter).
      3. Deterministically classify severity for each affected order.
      4. Aggregate results and return the analysis.
    """
    parsed = _parse_disruption(disruption)

    cities: list[str] = parsed.get("affected_region_cities", [])
    states: list[str] = parsed.get("affected_region_states", [])
    delay_days: int = int(parsed.get("estimated_delay_days", 5))
    summary: str = parsed.get("disruption_summary", disruption)
    search_query: str = parsed.get("search_query", disruption)

    # Build metadata filter — orders from sellers in affected cities/states
    where_filter: dict | None = None
    if states:
        if len(states) == 1:
            where_filter = {"seller_state": states[0]}
        else:
            where_filter = {"seller_state": {"$in": states}}

    hits = vector_store.hybrid_search(
        query=search_query,
        metadata_filters=where_filter,
        n_results=500,
    )

    # If we also have specific cities, further filter hits in-memory for
    # better precision while keeping the broader state-level recall.
    if cities:
        city_set = set(c.lower() for c in cities)
        city_hits = [h for h in hits if h["metadata"].get("seller_city", "") in city_set]
        # Fall back to state-level hits if city filter is too restrictive
        if len(city_hits) >= 5:
            hits = city_hits

    # De-duplicate by order_id (keep first occurrence per order)
    seen_orders: set[str] = set()
    unique_hits: list[dict] = []
    for h in hits:
        oid = h["metadata"].get("order_id", "")
        if oid and oid not in seen_orders:
            seen_orders.add(oid)
            unique_hits.append(h)

    # Build AffectedOrder objects and classify severity
    affected: list[AffectedOrder] = []
    severity_counts: dict[str, int] = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    total_weight = 0.0
    heavy_count = 0

    for h in unique_hits:
        m = h["metadata"]
        weight = float(m.get("product_weight_g", 0))
        freight = float(m.get("freight_value", 0))
        sla = int(m.get("original_sla_days", 30))
        is_hb = bool(m.get("is_heavy_bulky", False))

        sev = _classify_severity(weight, freight, sla, delay_days, is_hb)
        severity_counts[sev.value] += 1
        total_weight += weight
        if is_hb:
            heavy_count += 1

        affected.append(
            AffectedOrder(
                order_id=m.get("order_id", ""),
                customer_id=m.get("customer_id", ""),
                seller_id=m.get("seller_id", ""),
                seller_city=m.get("seller_city"),
                seller_state=m.get("seller_state"),
                customer_city=m.get("customer_city"),
                customer_state=m.get("customer_state"),
                product_id=m.get("product_id", ""),
                product_category=m.get("product_category"),
                product_weight_g=weight,
                price=float(m.get("price", 0)),
                freight_value=freight,
                order_status=m.get("order_status"),
                original_sla_days=sla,
                is_heavy_bulky=is_hb,
            )
        )

    avg_weight_kg = (total_weight / len(affected) / 1000) if affected else 0

    region_label = ", ".join(cities) if cities else ", ".join(states)

    return LogisticsAnalysis(
        disruption_summary=summary,
        affected_region=region_label.title(),
        estimated_delay_days=delay_days,
        total_affected_orders=len(affected),
        affected_orders=affected,
        severity_breakdown=severity_counts,
        avg_freight_weight_kg=round(avg_weight_kg, 2),
        heavy_bulky_order_count=heavy_count,
        analysis_notes=(
            f"Parsed disruption via LLM. Retrieved {len(hits)} raw hits from vector store, "
            f"de-duplicated to {len(affected)} unique orders. "
            f"Severity classified using deterministic rules based on SLA, weight, and freight."
        ),
    )
