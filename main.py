import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from graph import (
    CATALOGUE_VERSION,
    DEFAULT_LANGSMITH_PROJECT,
    PendingAction,
    _get_secure_tracer,
    get_localized_offer,
    get_usage_note,
    is_resolution_message,
    resolve_pending_approval,
    respond,
)
from postgres import DEMO_CUSTOMERS, get_random_customer

app = FastAPI(title="Telecom Multi-Step Agentic Portfolio", version="2.0.0")

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "static" / "index.html"
LATEST_EVAL_PATH = BASE_DIR / "eval" / "results" / "latest.json"

INTENT_META = {
    "pt": {
        "support": {
            "label": "Suporte Técnico & Retenção",
            "department": "Diagnóstico ReAct / Atendimento Especializado",
        },
        "billing": {
            "label": "Faturamento & Auditoria de Cobrança",
            "department": "Financeiro / Estorno com Guardrails",
        },
        "offer": {
            "label": "Vendas, Upgrade & Ofertas",
            "department": "Comercial / Upsell Personalizado (LGPD)",
        },
        "faq": {
            "label": "FAQ & Status da Conta",
            "department": "Autoatendimento / Relacionamento",
        },
    },
    "en": {
        "support": {
            "label": "Technical Support & Retention",
            "department": "ReAct Diagnostics / Specialized Care",
        },
        "billing": {
            "label": "Billing & Charge Audit",
            "department": "Finance / Guardrailed Credits",
        },
        "offer": {
            "label": "Sales, Upgrades & Offers",
            "department": "Commercial / Personalized Upsell (LGPD)",
        },
        "faq": {
            "label": "FAQ & Account Status",
            "department": "Self-Service / Customer Care",
        },
    },
}


class DemoMessage(BaseModel):
    message: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    thread_id: str | None = None


class DemoReply(BaseModel):
    demo: bool = True
    thread_id: str
    customer_id: str
    intent: str
    reply: str
    handoff: bool
    queue: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    customer_id: str | None = None
    thread_id: str | None = None
    lang: Literal["pt", "en"] = "pt"


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=120)
    customer_id: str | None = None
    approved: bool
    lang: Literal["pt", "en"] = "pt"
    pending_action: dict[str, Any] | None = None


def _pick_customer(customer_id: str | None) -> dict[str, Any]:
    if customer_id:
        match = next((c for c in DEMO_CUSTOMERS if c["id"] == customer_id), None)
        if match:
            return deepcopy(match)
    return get_random_customer()


def _build_trace_nodes(
    intent: str,
    tool_calls: list[dict[str, Any]],
    pending: Any,
    policy_blocked: bool,
    handoff: bool,
    upsell: dict[str, Any],
    *,
    fast_path: bool = False,
) -> list[str]:
    nodes = ["start", "postgres", "agent"]
    if tool_calls:
        nodes.append("tools")
    if policy_blocked or any(
        c.get("tool") in ("apply_bill_credit", "change_or_cancel_plan") for c in tool_calls
    ):
        nodes.append("guardrail")
    if pending or any(c.get("output", {}).get("approved_by_human") is not None for c in tool_calls):
        nodes.append("hitl")
    if handoff:
        nodes.append("handoff")
    if upsell.get("eligible"):
        nodes.append("cache")
    if not pending and not fast_path:
        nodes.append("llm")
    if upsell.get("show"):
        nodes.append("upsell")
    nodes.append("end")
    return nodes


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "mode": "synthetic-demo"}


@app.get("/api/eval")
def latest_eval() -> dict[str, Any]:
    if not LATEST_EVAL_PATH.is_file():
        return {"available": False}
    try:
        report = json.loads(LATEST_EVAL_PATH.read_text(encoding="utf-8"))
        return {"available": True, "report": report}
    except (OSError, json.JSONDecodeError):
        return {"available": False}


@app.get("/api/observability")
def observability_status() -> dict[str, Any]:
    openai_ok = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    ls_key_present = bool(os.environ.get("LANGSMITH_API_KEY", "").strip())
    ls_project = (
        os.environ.get("LANGSMITH_PROJECT", DEFAULT_LANGSMITH_PROJECT).strip()
        or DEFAULT_LANGSMITH_PROJECT
    )
    ls_endpoint = os.environ.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").strip()
    ls_status = "not_configured"
    ls_projects_found: list[str] = []
    if ls_key_present:
        pair = _get_secure_tracer()
        if pair is not None:
            _, client = pair
            try:
                projects = list(client.list_projects(limit=5))
                ls_projects_found = [p.name for p in projects]
                ls_status = "connected"
            except Exception as exc:
                ls_status = f"error: {type(exc).__name__}: {str(exc)[:180]}"
    return {
        "openai_configured": openai_ok,
        "langsmith_configured": ls_key_present,
        "langsmith_project": ls_project,
        "langsmith_endpoint": ls_endpoint,
        "langsmith_status": ls_status,
        "langsmith_projects_sample": ls_projects_found,
    }


@app.get("/api/customers")
def list_customers() -> dict[str, Any]:
    llm_mode = "openai" if os.environ.get("OPENAI_API_KEY", "").strip() else "deterministic"
    return {"customers": deepcopy(DEMO_CUSTOMERS), "llm_mode": llm_mode}


@app.post("/webhook/demo", response_model=DemoReply)
def demo_webhook(payload: DemoMessage) -> DemoReply:
    customer = get_random_customer()
    result = respond(customer, payload.message, thread_id=payload.thread_id, enable_hitl=False)
    return DemoReply(
        thread_id=result["thread_id"],
        customer_id=customer["id"],
        intent=result["intent"],
        reply=result["reply"],
        handoff=result["handoff"],
        queue=result["queue"],
    )


@app.post("/api/chat")
def interactive_chat(payload: ChatRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    customer = _pick_customer(payload.customer_id)
    lang = payload.lang
    result = respond(
        customer,
        payload.message,
        thread_id=payload.thread_id,
        lang=lang,
        enable_hitl=True,
    )
    intent = result["intent"]
    handoff = bool(result["handoff"])
    pending = result.get("pending_approval")
    policy_blocked = bool(result.get("policy_blocked"))
    tool_calls = list(result.get("tool_calls", []))
    resolved_signal = bool(result.get("resolved_signal")) or is_resolution_message(payload.message)
    usage_note = result.get("usage_note") or get_usage_note(customer["id"], lang)
    ready_for_upsell = (not pending) and (not policy_blocked) and (
        (intent == "offer") or (resolved_signal and not handoff)
    )

    if pending:
        upsell = {
            "show": False,
            "eligible": False,
            "reason": "awaiting_hitl_approval",
            "title": "",
            "message": "",
        }
    elif handoff:
        upsell = {
            "show": True,
            "eligible": False,
            "reason": "handoff_priority",
            "title": (
                "Upsell Paused — Care Comes First"
                if lang == "en"
                else "Upsell Pausado — Cuidado em Primeiro Lugar"
            ),
            "message": (
                "Because there is a technical support or escalation request, we prioritize human care (handoff) instead of pushing offers."
                if lang == "en"
                else "Como há uma demanda de suporte técnico ou escalonamento, priorizamos o atendimento humano (handoff) sem empurrar ofertas."
            ),
        }
    elif not ready_for_upsell:
        upsell = {
            "show": False,
            "eligible": False,
            "reason": "awaiting_resolution",
            "title": "",
            "message": "",
        }
    elif customer.get("marketing_opt_in") is not True:
        upsell = {
            "show": True,
            "eligible": False,
            "reason": "lgpd_no_consent",
            "title": (
                "Upsell Blocked — LGPD Compliance"
                if lang == "en"
                else "Upsell Bloqueado — Conformidade LGPD"
            ),
            "message": (
                "Customer profile has no marketing consent (marketing_opt_in = false). Offer catalogue was not accessed."
                if lang == "en"
                else "Perfil sem consentimento de marketing (marketing_opt_in = false). Catálogo não acessado."
            ),
        }
    else:
        offer_text = result.get("upsell_offer") or get_localized_offer(
            tuple(sorted(customer["interests"])), lang
        )
        upsell = {
            "show": True,
            "eligible": True,
            "reason": "post_resolution_usage_match" if resolved_signal else "requested_offer_match",
            "title": (
                "Usage-Based Upsell Recommendation"
                if lang == "en"
                else "Oferta Baseada no Seu Consumo"
            ),
            "usage_note": usage_note,
            "message": (
                f"Based on {usage_note}: {offer_text}"
                if lang == "en"
                else f"Com base em {usage_note}: {offer_text}"
            ),
            "catalogue_version": CATALOGUE_VERSION,
        }

    trace_nodes = _build_trace_nodes(
        intent,
        tool_calls,
        pending,
        policy_blocked,
        handoff,
        upsell,
        fast_path=bool(result.get("fast_path")),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    llm_mode = "openai" if os.environ.get("OPENAI_API_KEY", "").strip() else "deterministic"
    meta = INTENT_META[lang].get(intent, {"label": intent, "department": intent})

    return {
        "thread_id": result["thread_id"],
        "lang": lang,
        "customer": customer,
        "intent": intent,
        "intent_label": meta["label"],
        "department": meta["department"],
        "status": result.get("status", "completed"),
        "fast_path": bool(result.get("fast_path")),
        "llm_calls": int(result.get("llm_calls", 0)),
        "pending_approval": pending,
        "tool_calls": tool_calls,
        "policy_blocked": policy_blocked,
        "reply": result["reply"],
        "handoff": handoff,
        "queue": result["queue"],
        "upsell": upsell,
        "trace_nodes": trace_nodes,
        "llm_mode": llm_mode,
        "latency_ms": latency_ms,
    }


@app.post("/api/approve")
def approve_action(payload: ApprovalRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    customer = _pick_customer(payload.customer_id)
    override: PendingAction | None = None
    if payload.pending_action:
        override = payload.pending_action  # type: ignore[assignment]
    result = resolve_pending_approval(
        customer,
        payload.thread_id,
        payload.approved,
        lang=payload.lang,
        pending_override=override,
    )
    intent = result.get("intent", "billing")
    tool_calls = list(result.get("tool_calls", []))
    upsell = {"show": False, "eligible": False, "reason": "post_hitl_decision"}
    trace_nodes = _build_trace_nodes(intent, tool_calls, None, False, False, upsell)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    llm_mode = "openai" if os.environ.get("OPENAI_API_KEY", "").strip() else "deterministic"
    meta = INTENT_META[payload.lang].get(intent, {"label": intent, "department": intent})

    return {
        "thread_id": payload.thread_id,
        "lang": payload.lang,
        "customer": customer,
        "intent": intent,
        "intent_label": meta["label"],
        "department": meta["department"],
        "status": "completed",
        "approved": payload.approved,
        "pending_approval": None,
        "tool_calls": tool_calls,
        "reply": result["reply"],
        "handoff": False,
        "queue": None,
        "upsell": upsell,
        "trace_nodes": trace_nodes,
        "llm_mode": llm_mode,
        "latency_ms": latency_ms,
    }
