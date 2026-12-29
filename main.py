"""FastAPI ingress with interactive two-panel UI and LangGraph demo endpoints."""
#kiarash
import os
import time
from copy import deepcopy
from pathlib import Path

from typing import Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from graph import (
    CATALOGUE_VERSION,
    DEFAULT_LANGSMITH_PROJECT,
    _get_secure_tracer,
    get_localized_offer,
    get_usage_note,
    is_resolution_message,
    respond,
)
from postgres import DEMO_CUSTOMERS, get_random_customer

app = FastAPI(title="Telecom Agentic Portfolio", version="1.2.0")

INDEX_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"

INTENT_META = {
    "pt": {
        "support": {
            "label": "Suporte Técnico & Retenção",
            "department": "Atendimento Especializado (Handoff Humano)",
        },
        "billing": {
            "label": "Faturamento & Cobrança",
            "department": "Financeiro / Faturas",
        },
        "offer": {
            "label": "Vendas & Ofertas",
            "department": "Comercial / Upsell Personalizado",
        },
        "faq": {
            "label": "FAQ & Informações do Plano",
            "department": "Autoatendimento / Relacionamento",
        },
    },
    "en": {
        "support": {
            "label": "Technical Support & Retention",
            "department": "Specialized Care (Human Handoff)",
        },
        "billing": {
            "label": "Billing & Invoices",
            "department": "Finance / Billing",
        },
        "offer": {
            "label": "Sales & Offers",
            "department": "Commercial / Personalized Upsell",
        },
        "faq": {
            "label": "FAQ & Plan Status",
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


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mode": "synthetic-demo"}


@app.get("/api/observability")
def observability_status() -> dict:
    """Safe non-secret diagnostic for OpenAI and LangSmith connectivity."""
    openai_ok = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    ls_key_present = bool(os.environ.get("LANGSMITH_API_KEY", "").strip())
    ls_project = os.environ.get("LANGSMITH_PROJECT", DEFAULT_LANGSMITH_PROJECT).strip() or DEFAULT_LANGSMITH_PROJECT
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
def list_customers() -> dict:
    llm_mode = "openai" if os.environ.get("OPENAI_API_KEY", "").strip() else "deterministic"
    return {"customers": deepcopy(DEMO_CUSTOMERS), "llm_mode": llm_mode}


@app.post("/webhook/demo", response_model=DemoReply)
def demo_webhook(payload: DemoMessage) -> DemoReply:
    customer = get_random_customer()
    result = respond(customer, payload.message, thread_id=payload.thread_id)
    return DemoReply(
        thread_id=result["thread_id"],
        customer_id=customer["id"],
        intent=result["intent"],
        reply=result["reply"],
        handoff=result["handoff"],
        queue=result["queue"],
    )


@app.post("/api/chat")
def interactive_chat(payload: ChatRequest) -> dict:
    t0 = time.perf_counter()
    if payload.customer_id:
        match = next((c for c in DEMO_CUSTOMERS if c["id"] == payload.customer_id), None)
        customer = deepcopy(match) if match else get_random_customer()
    else:
        customer = get_random_customer()

    lang = payload.lang
    result = respond(customer, payload.message, thread_id=payload.thread_id, lang=lang)
    intent = result["intent"]
    handoff = bool(result["handoff"])
    resolved_signal = bool(result.get("resolved_signal")) or is_resolution_message(payload.message)
    usage_note = result.get("usage_note") or get_usage_note(customer["id"], lang)
    ready_for_upsell = (intent == "offer") or (resolved_signal and not handoff)

    if handoff:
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
                "Because there is a technical support or cancellation request, we prioritize human care (handoff) instead of pushing offers."
                if lang == "en"
                else "Como há uma demanda de suporte técnico ou cancelamento, priorizamos o atendimento humano (handoff) sem empurrar ofertas."
            ),
        }
    elif not ready_for_upsell:
        upsell = {
            "show": False,
            "eligible": False,
            "reason": "awaiting_resolution",
            "title": (
                "Upsell Held — Listening First"
                if lang == "en"
                else "Upsell em Espera — Primeiro Resolver"
            ),
            "message": (
                "We don't push offers on every message. Once the customer confirms everything is resolved, we present a usage-based offer."
                if lang == "en"
                else "Não empurramos ofertas a cada pergunta. Só após resolver o atendimento e o cliente confirmar que está tudo certo, sugerimos uma oferta baseada no consumo."
            ),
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
        offer_text = result.get("upsell_offer") or get_localized_offer(tuple(sorted(customer["interests"])), lang)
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

    trace_nodes = ["start", "postgres", "classify", intent]
    if intent == "support":
        trace_nodes.append("handoff")
    if upsell["eligible"]:
        trace_nodes.append("cache")
    trace_nodes.append("llm")
    if upsell["show"]:
        trace_nodes.append("upsell")
    trace_nodes.append("end")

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
        "reply": result["reply"],
        "handoff": handoff,
        "queue": result["queue"],
        "upsell": upsell,
        "trace_nodes": trace_nodes,
        "llm_mode": llm_mode,
        "latency_ms": latency_ms,
    }
