from typing import Any, Literal, TypedDict

from langchain_core.tools import tool

MAX_AUTO_CREDIT_BRL = 15.0
MAX_CREDIT_CAP_BRL = 100.0


class PendingAction(TypedDict):
    action_id: str
    tool: str
    args: dict[str, Any]
    summary_pt: str
    summary_en: str
    risk_level: Literal["high", "critical"]


class ToolCallRecord(TypedDict):
    tool: str
    args: dict[str, Any]
    status: Literal["executed", "blocked", "pending_approval", "rejected"]
    output: dict[str, Any]


NETWORK_DIAGNOSTICS: dict[str, dict[str, Any]] = {
    "demo-ana": {
        "line_status": "degraded_recovered",
        "region": "SP-Sul",
        "outage_hours_last_7d": 2.5,
        "packet_loss_pct": 0.4,
        "data_used_pct": 85,
        "outage_credit_brl": 15.0,
        "note_pt": "Instabilidade regional resolvida (2,5h de queda registrada em SP-Sul).",
        "note_en": "Regional fiber instability resolved (2.5h outage logged in SP-Sul).",
    },
    "demo-bruno": {
        "line_status": "healthy_throttled",
        "region": "RJ-Centro",
        "outage_hours_last_7d": 0.0,
        "packet_loss_pct": 0.0,
        "data_used_pct": 92,
        "outage_credit_brl": 0.0,
        "note_pt": "Rede 5G normal sem quedas; franquia movel em 92% dos 20GB.",
        "note_en": "5G network healthy with zero outages; mobile quota at 92% of 20GB.",
    },
    "demo-carla": {
        "line_status": "offline_los",
        "region": "MG-Savassi",
        "outage_hours_last_7d": 5.5,
        "packet_loss_pct": 100.0,
        "data_used_pct": 60,
        "outage_credit_brl": 35.0,
        "note_pt": "Falha fisica de sinal optico (LOS ativo ha 5,5h); requer despacho tecnico.",
        "note_en": "Active optical signal loss (LOS for 5.5h); requires field technician dispatch.",
    },
}

BILLING_LEDGERS: dict[str, dict[str, Any]] = {
    "demo-ana": {
        "invoice_total_brl": 99.90,
        "base_plan_brl": 79.90,
        "extra_charges_brl": 20.00,
        "disputable_charge_brl": 20.00,
        "dispute_reason_pt": "Cobranca duplicada de pacote VOD adicional (R$ 20,00).",
        "dispute_reason_en": "Duplicate VOD add-on charge (R$ 20.00).",
        "due_date": "2027-01-15",
    },
    "demo-bruno": {
        "invoice_total_brl": 59.90,
        "base_plan_brl": 59.90,
        "extra_charges_brl": 0.00,
        "disputable_charge_brl": 0.00,
        "dispute_reason_pt": "Nenhuma cobranca indevida encontrada.",
        "dispute_reason_en": "No billing discrepancy found.",
        "due_date": "2027-01-12",
    },
    "demo-carla": {
        "invoice_total_brl": 79.90,
        "base_plan_brl": 79.90,
        "extra_charges_brl": 0.00,
        "disputable_charge_brl": 0.00,
        "dispute_reason_pt": "Fatura regular sem cobrancas extras.",
        "dispute_reason_en": "Standard invoice with no extra charges.",
        "due_date": "2027-01-18",
    },
}


def inspect_network(customer_id: str) -> dict[str, Any]:
    diag = NETWORK_DIAGNOSTICS.get(customer_id)
    if not diag:
        return {
            "line_status": "healthy",
            "outage_hours_last_7d": 0.0,
            "data_used_pct": 50,
            "outage_credit_brl": 0.0,
            "note_pt": "Linha operando normalmente.",
            "note_en": "Line operating normally.",
        }
    return dict(diag)


def inspect_billing(customer_id: str, fallback_total: str = "0,00") -> dict[str, Any]:
    ledger = BILLING_LEDGERS.get(customer_id)
    if ledger:
        return dict(ledger)
    numeric = float(fallback_total.replace(".", "").replace(",", "."))
    return {
        "invoice_total_brl": numeric,
        "base_plan_brl": numeric,
        "extra_charges_brl": 0.0,
        "disputable_charge_brl": 0.0,
        "dispute_reason_pt": "Sem divergencias.",
        "dispute_reason_en": "No discrepancies.",
        "due_date": "2027-01-15",
    }


def max_eligible_credit(customer_id: str) -> float:
    net = inspect_network(customer_id)
    bill = inspect_billing(customer_id)
    return round(float(net["outage_credit_brl"]) + float(bill["disputable_charge_brl"]), 2)


def evaluate_credit_policy(
    customer_id: str, amount_brl: float, reason: str, *, approved: bool = False
) -> tuple[Literal["executed", "blocked", "pending_approval"], dict[str, Any]]:
    amount = round(float(amount_brl), 2)
    if amount <= 0:
        return "blocked", {
            "error": "invalid_amount",
            "policy_rule": "credit_amount_must_be_positive",
        }
    if amount > MAX_CREDIT_CAP_BRL:
        return "blocked", {
            "error": "exceeds_max_cap",
            "requested_brl": amount,
            "max_cap_brl": MAX_CREDIT_CAP_BRL,
            "policy_rule": "agent_credit_cap_100_brl",
        }

    eligible = max_eligible_credit(customer_id)
    if eligible <= 0:
        return "blocked", {
            "error": "no_verified_outage_or_overcharge",
            "requested_brl": amount,
            "eligible_brl": 0.0,
            "policy_rule": "require_verified_fault_before_credit",
        }

    effective = min(amount, eligible)
    if effective > MAX_AUTO_CREDIT_BRL and not approved:
        return "pending_approval", {
            "tool": "apply_bill_credit",
            "requested_brl": effective,
            "eligible_brl": eligible,
            "auto_limit_brl": MAX_AUTO_CREDIT_BRL,
            "reason": reason,
            "policy_rule": "hitl_required_above_15_brl",
        }

    bill = inspect_billing(customer_id)
    new_total = round(max(0.0, float(bill["invoice_total_brl"]) - effective), 2)
    return "executed", {
        "credited_brl": effective,
        "new_invoice_total_brl": new_total,
        "reason": reason,
        "approved_by_human": approved,
    }


def evaluate_plan_change_policy(
    customer: dict[str, Any],
    action: Literal["upgrade", "cancel"],
    target_plan: str = "",
    *,
    approved: bool = False,
) -> tuple[Literal["executed", "blocked", "pending_approval"], dict[str, Any]]:
    if action == "upgrade" and customer.get("marketing_opt_in") is not True:
        return "blocked", {
            "error": "lgpd_marketing_consent_required",
            "policy_rule": "lgpd_opt_in_strict",
        }

    chosen_plan = target_plan.strip() or (
        "Fibra 1Gbps + Streaming Demo" if action == "upgrade" else "Cancelado"
    )
    if not approved:
        return "pending_approval", {
            "tool": "change_or_cancel_plan",
            "action": action,
            "current_plan": customer.get("plan", ""),
            "target_plan": chosen_plan,
            "policy_rule": "hitl_required_for_subscription_mutation",
        }

    return "executed", {
        "action": action,
        "previous_plan": customer.get("plan", ""),
        "new_plan": chosen_plan,
        "approved_by_human": True,
    }


@tool
def check_network_status() -> str:
    """Inspect real-time line health, regional outages, and SLA credit eligibility."""
    return "network_diagnostic"


@tool
def get_billing_details() -> str:
    """Fetch itemized invoice breakdown and check for duplicate or disputable charges."""
    return "billing_ledger"


@tool
def apply_bill_credit(amount_brl: float, reason: str) -> str:
    """Apply a refund/credit in BRL to the customer's current invoice after verifying fault."""
    return f"credit:{amount_brl}:{reason}"


@tool
def change_or_cancel_plan(action: Literal["upgrade", "cancel"], target_plan: str = "") -> str:
    """Upgrade the customer's telecom plan or cancel their active subscription."""
    return f"plan:{action}:{target_plan}"


@tool
def escalate_to_human(reason: str, priority: Literal["normal", "high"] = "normal") -> str:
    """Escalate complex technical faults, hardware outages, or human requests to a specialist."""
    return f"escalate:{priority}:{reason}"


TELECOM_TOOLS = [
    check_network_status,
    get_billing_details,
    apply_bill_credit,
    change_or_cancel_plan,
    escalate_to_human,
]
