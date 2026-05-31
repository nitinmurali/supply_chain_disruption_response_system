"""Mitigation Agent — decides on per-order mitigation actions."""

from __future__ import annotations

from datetime import datetime, timedelta

from src.models.schemas import (
    AffectedOrder,
    LogisticsAnalysis,
    MitigationAction,
    MitigationDecision,
    MitigationPlan,
    SeverityLevel,
)
from src.agents.llm_helper import call_llm_json

# ---------------------------------------------------------------------------
# Deterministic mitigation rules
# ---------------------------------------------------------------------------

# Assumption: orders already delivered are excluded upstream.
# Assumption: "reroute" is feasible only for non-heavy-bulky items (lighter
#             parcels can be redirected through alternative hubs).


def _deterministic_decision(
    order: AffectedOrder,
    delay_days: int,
) -> MitigationDecision:
    """Apply rule-based logic to choose the best mitigation action.

    Rules (applied in priority order):
      1. If delay would push delivery >15 days past original SLA AND price < R$100
         → CANCEL (refund cheaper than warehousing/rerouting).
      2. If item is heavy/bulky → DELAY (rerouting large freight is impractical).
      3. If delay > 50 % of SLA → REROUTE through an alternate hub.
      4. Otherwise → DELAY with updated ETA.
    """
    sla = order.original_sla_days or 30
    remaining_after = max(sla - delay_days, 0)
    price = order.price or 0

    # Severity
    severity = _severity(order, delay_days)

    # Decision
    if remaining_after == 0 and delay_days > 15 and price < 100:
        action = MitigationAction.CANCEL
        reasoning = (
            f"Delay of {delay_days}d exceeds SLA by >15 days and order value "
            f"(R${price:.2f}) makes cancellation more cost-effective than holding."
        )
        compensation = "Full refund"
    elif order.is_heavy_bulky:
        action = MitigationAction.DELAY
        reasoning = (
            f"Heavy/bulky item ({order.product_category}) — rerouting impractical. "
            f"Customer will be notified of the {delay_days}-day delay."
        )
        compensation = "10% discount coupon on next order"
    elif sla > 0 and delay_days / sla > 0.5:
        action = MitigationAction.REROUTE
        reasoning = (
            f"Delay ({delay_days}d) exceeds 50% of original SLA ({sla}d). "
            f"Lightweight item eligible for rerouting through an alternate logistics hub."
        )
        compensation = "Free shipping on next order"
    else:
        action = MitigationAction.DELAY
        reasoning = (
            f"Moderate delay ({delay_days}d) within tolerance for SLA ({sla}d). "
            f"Customer will receive updated delivery estimate."
        )
        compensation = None

    # Compute new estimated delivery
    new_eta = None
    if order.order_estimated_delivery_date:
        try:
            orig = datetime.fromisoformat(str(order.order_estimated_delivery_date)[:10])
            if action == MitigationAction.REROUTE:
                new_eta = (orig + timedelta(days=max(delay_days - 2, 1))).isoformat()[:10]
            elif action == MitigationAction.DELAY:
                new_eta = (orig + timedelta(days=delay_days)).isoformat()[:10]
        except (ValueError, TypeError):
            pass

    return MitigationDecision(
        order_id=order.order_id,
        customer_id=order.customer_id,
        product_category=order.product_category,
        severity=severity,
        recommended_action=action,
        reasoning=reasoning,
        new_estimated_delivery=new_eta,
        compensation_offered=compensation,
    )


def _severity(order: AffectedOrder, delay_days: int) -> SeverityLevel:
    sla = order.original_sla_days or 30
    remaining = max(sla - delay_days, 0)
    weight = order.product_weight_g or 0

    if remaining <= 3 and order.is_heavy_bulky:
        return SeverityLevel.CRITICAL
    if sla > 0 and delay_days / sla > 0.5:
        return SeverityLevel.HIGH
    if weight > 10_000:
        return SeverityLevel.HIGH
    if sla > 0 and delay_days / sla > 0.3:
        return SeverityLevel.MEDIUM
    return SeverityLevel.LOW


# ---------------------------------------------------------------------------
# LLM-enhanced reasoning for edge cases (optional — used for CRITICAL orders)
# ---------------------------------------------------------------------------

_MITIGATION_SYSTEM = """\
You are a supply chain mitigation specialist. Given the details of a CRITICAL
order that is affected by a logistics disruption, decide the best course of
action and explain your reasoning.

Return a JSON object:
{
  "recommended_action": "delay" | "reroute" | "cancel" | "expedite_post_disruption",
  "reasoning": "<2-3 sentence explanation>",
  "compensation_offered": "<what to offer the customer>"
}
Only output valid JSON with no markdown fences.
"""


def _llm_decision(order: AffectedOrder, delay_days: int, disruption: str) -> MitigationDecision:
    """Use the LLM for nuanced reasoning on critical orders."""
    prompt = (
        f"Disruption: {disruption}\n"
        f"Order ID: {order.order_id}\n"
        f"Product category: {order.product_category}\n"
        f"Weight: {order.product_weight_g}g, Price: R${order.price}\n"
        f"Heavy/Bulky: {order.is_heavy_bulky}\n"
        f"Original SLA: {order.original_sla_days} days\n"
        f"Estimated delay: {delay_days} days\n"
        f"Seller location: {order.seller_city}, {order.seller_state}\n"
        f"Customer location: {order.customer_city}, {order.customer_state}\n"
    )
    result = call_llm_json(_MITIGATION_SYSTEM, prompt)

    action_str = result.get("recommended_action", "delay")
    try:
        action = MitigationAction(action_str)
    except ValueError:
        action = MitigationAction.DELAY

    new_eta = None
    if order.order_estimated_delivery_date:
        try:
            orig = datetime.fromisoformat(str(order.order_estimated_delivery_date)[:10])
            offset = delay_days if action != MitigationAction.REROUTE else max(delay_days - 2, 1)
            new_eta = (orig + timedelta(days=offset)).isoformat()[:10]
        except (ValueError, TypeError):
            pass

    return MitigationDecision(
        order_id=order.order_id,
        customer_id=order.customer_id,
        product_category=order.product_category,
        severity=SeverityLevel.CRITICAL,
        recommended_action=action,
        reasoning=result.get("reasoning", ""),
        new_estimated_delivery=new_eta,
        compensation_offered=result.get("compensation_offered"),
    )


# ---------------------------------------------------------------------------
# Main agent entry point
# ---------------------------------------------------------------------------

def run(
    logistics: LogisticsAnalysis,
    disruption: str,
    use_llm_for_critical: bool = True,
) -> MitigationPlan:
    """Generate mitigation decisions for all affected orders.

    Deterministic rules handle LOW/MEDIUM/HIGH orders.
    Optionally, the LLM provides nuanced reasoning for CRITICAL orders.
    """
    decisions: list[MitigationDecision] = []
    delay = logistics.estimated_delay_days

    for order in logistics.affected_orders:
        sev = _severity(order, delay)

        if sev == SeverityLevel.CRITICAL and use_llm_for_critical:
            dec = _llm_decision(order, delay, disruption)
        else:
            dec = _deterministic_decision(order, delay)

        decisions.append(dec)

    action_summary: dict[str, int] = {}
    for d in decisions:
        action_summary[d.recommended_action.value] = (
            action_summary.get(d.recommended_action.value, 0) + 1
        )

    return MitigationPlan(
        total_orders_processed=len(decisions),
        action_summary=action_summary,
        decisions=decisions,
        plan_notes=(
            f"Processed {len(decisions)} orders. Deterministic rules applied for "
            f"LOW/MEDIUM/HIGH severity. "
            + (
                "LLM reasoning used for CRITICAL orders."
                if use_llm_for_critical
                else "All decisions made deterministically."
            )
        ),
    )
