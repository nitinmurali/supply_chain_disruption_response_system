"""Customer Success Agent — drafts personalized customer emails."""

from __future__ import annotations

from src.models.schemas import (
    CustomerCommunicationPlan,
    CustomerEmail,
    MitigationAction,
    MitigationDecision,
    MitigationPlan,
)
from src.agents.llm_helper import call_llm


# ---------------------------------------------------------------------------
# Email generation
# ---------------------------------------------------------------------------

_EMAIL_SYSTEM = """\
You are a customer success specialist for a Brazilian e-commerce company.
Draft a personalized, empathetic email to a customer whose order has been
delayed due to a logistics disruption.

Guidelines:
- Be warm, sincere, and concise (max 200 words for the body).
- Acknowledge the inconvenience.
- Clearly state the cause, new expected delivery date, and any compensation.
- If the order is being cancelled, explain why and confirm the refund.
- If the order is being rerouted, reassure the customer their item is safe.
- Close with a positive note and contact information.
- Write in English (the company communicates in English with international context).

Return ONLY the email body text — no subject line, no JSON, no markdown fences.
"""


def _build_email_prompt(decision: MitigationDecision, disruption_summary: str) -> str:
    action_label = {
        MitigationAction.DELAY: "delayed",
        MitigationAction.REROUTE: "rerouted through an alternate logistics hub",
        MitigationAction.CANCEL: "cancelled with a full refund",
        MitigationAction.EXPEDITE_POST_DISRUPTION: "expedited once the disruption clears",
    }
    return (
        f"Disruption: {disruption_summary}\n"
        f"Order ID: {decision.order_id}\n"
        f"Product category: {decision.product_category or 'general merchandise'}\n"
        f"Action taken: {action_label.get(decision.recommended_action, 'delayed')}\n"
        f"New estimated delivery: {decision.new_estimated_delivery or 'to be confirmed'}\n"
        f"Compensation: {decision.compensation_offered or 'none'}\n"
        f"Severity: {decision.severity.value}\n"
        f"Reasoning: {decision.reasoning}\n"
    )


def _subject_line(decision: MitigationDecision) -> str:
    if decision.recommended_action == MitigationAction.CANCEL:
        return f"Important Update: Your Order {decision.order_id} Has Been Cancelled"
    if decision.recommended_action == MitigationAction.REROUTE:
        return f"Delivery Update: Your Order {decision.order_id} Is Being Rerouted"
    return f"Delivery Update: Your Order {decision.order_id}"


# ---------------------------------------------------------------------------
# Main agent entry point
# ---------------------------------------------------------------------------

def run(
    mitigation: MitigationPlan,
    disruption_summary: str,
    max_emails: int = 5,
) -> CustomerCommunicationPlan:
    """Draft sample customer emails for the most impacted orders.

    To conserve LLM calls, we generate emails only for a sample of
    the most severe orders (up to max_emails).
    """
    # Prioritise CRITICAL > HIGH > MEDIUM > LOW
    priority = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    sorted_decisions = sorted(
        mitigation.decisions,
        key=lambda d: priority.get(d.severity.value, 4),
    )

    sample = sorted_decisions[:max_emails]
    emails: list[CustomerEmail] = []

    for decision in sample:
        prompt = _build_email_prompt(decision, disruption_summary)
        body = call_llm(
            system_prompt=_EMAIL_SYSTEM,
            user_prompt=prompt,
            temperature=0.5,
        )

        emails.append(
            CustomerEmail(
                order_id=decision.order_id,
                customer_id=decision.customer_id,
                subject=_subject_line(decision),
                body=body.strip(),
            )
        )

    return CustomerCommunicationPlan(
        total_emails_drafted=len(emails),
        sample_emails=emails,
        communication_notes=(
            f"Generated {len(emails)} sample emails for the highest-severity orders. "
            f"In production, all {mitigation.total_orders_processed} affected customers "
            f"would receive tailored notifications."
        ),
    )
