"""FastAPI ingress with interactive two-panel UI and LangGraph demo endpoints."""
#kiarash
import os
import time
from copy import deepcopy
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from graph import CATALOGUE_VERSION, cached_offer, respond
from postgres import DEMO_CUSTOMERS, get_random_customer

app = FastAPI(title="Telecom Agentic Portfolio", version="1.1.0")

INDEX_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"

INTENT_META = {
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


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mode": "synthetic-demo"}


@app.get("/api/customers")
def list_customers() -> dict:
    return {"customers": deepcopy(DEMO_CUSTOMERS)}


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

    result = respond(customer, payload.message, thread_id=payload.thread_id)
    intent = result["intent"]
    handoff = bool(result["handoff"])

    if handoff:
        upsell = {
            "eligible": False,
            "reason": "handoff_priority",
            "title": "Upsell Pausado — Cuidado em Primeiro Lugar",
            "message": "Como há uma demanda de suporte técnico ou cancelamento, priorizamos o atendimento humano (handoff) sem empurrar ofertas.",
        }
    elif customer.get("marketing_opt_in") is not True:
        upsell = {
            "eligible": False,
            "reason": "lgpd_no_consent",
            "title": "Upsell Bloqueado — Conformidade LGPD",
            "message": "Perfil sem consentimento de marketing (marketing_opt_in = false). Catálogo não acessado.",
        }
    else:
        offer_text = cached_offer(tuple(sorted(customer["interests"])), CATALOGUE_VERSION)
        upsell = {
            "eligible": True,
            "reason": "consented_match",
            "title": "Recomendação de Upsell Personalizada",
            "message": offer_text,
            "catalogue_version": CATALOGUE_VERSION,
        }

    trace_nodes = ["start", "postgres", "classify", intent]
    if intent == "support":
        trace_nodes.append("handoff")
    if upsell["eligible"]:
        trace_nodes.append("cache")
    trace_nodes.extend(["llm", "upsell", "end"])

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    llm_mode = "openai" if os.environ.get("OPENAI_API_KEY", "").strip() else "deterministic"
    meta = INTENT_META.get(intent, {"label": intent, "department": intent})

    return {
        "thread_id": result["thread_id"],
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
