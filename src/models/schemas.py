"""Pydantic data models for the supply chain disruption system."""

from __future__ import annotations
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


class MitigationAction(str, Enum):
    DELAY = "delay"
    REROUTE = "reroute"
    CANCEL = "cancel"
    EXPEDITE_POST_DISRUPTION = "expedite_post_disruption"


class SeverityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DisruptionQuery(BaseModel):
    """User-provided disruption scenario."""
    description: str = Field(..., description="Natural-language disruption description")


class AffectedOrder(BaseModel):
    """An order identified as impacted by the disruption."""
    order_id: str
    customer_id: str
    customer_city: str | None = None
    customer_state: str | None = None
    seller_id: str
    seller_city: str | None = None
    seller_state: str | None = None
    product_id: str
    product_category: str | None = None
    product_weight_g: float | None = None
    price: float | None = None
    freight_value: float | None = None
    order_status: str | None = None
    order_purchase_timestamp: str | None = None
    order_estimated_delivery_date: str | None = None
    original_sla_days: int | None = None
    is_heavy_bulky: bool = False


class LogisticsAnalysis(BaseModel):
    """Output of the Logistics Analyst Agent."""
    disruption_summary: str
    affected_region: str
    estimated_delay_days: int
    total_affected_orders: int
    affected_orders: list[AffectedOrder]
    severity_breakdown: dict[str, int] = Field(
        default_factory=dict,
        description="Count of orders per severity level",
    )
    avg_freight_weight_kg: float | None = None
    heavy_bulky_order_count: int = 0
    analysis_notes: str = ""


class MitigationDecision(BaseModel):
    """Decision for a single affected order."""
    order_id: str
    customer_id: str
    product_category: str | None = None
    severity: SeverityLevel
    recommended_action: MitigationAction
    reasoning: str
    new_estimated_delivery: str | None = None
    compensation_offered: str | None = None


class MitigationPlan(BaseModel):
    """Output of the Mitigation Agent."""
    total_orders_processed: int
    action_summary: dict[str, int] = Field(
        default_factory=dict,
        description="Count of orders per mitigation action",
    )
    decisions: list[MitigationDecision]
    plan_notes: str = ""


class CustomerEmail(BaseModel):
    """A drafted customer communication."""
    order_id: str
    customer_id: str
    subject: str
    body: str
    tone: str = "empathetic"


class CustomerCommunicationPlan(BaseModel):
    """Output of the Customer Success Agent."""
    total_emails_drafted: int
    sample_emails: list[CustomerEmail]
    communication_notes: str = ""


class DisruptionReport(BaseModel):
    """Final consolidated report from the orchestrator."""
    disruption_input: str
    logistics_analysis: LogisticsAnalysis
    mitigation_plan: MitigationPlan
    customer_communications: CustomerCommunicationPlan
    execution_log: list[str] = Field(default_factory=list)
