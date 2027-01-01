import json
import os
import re
import uuid
from functools import lru_cache
from operator import add
from typing import Annotated, Any, Literal, TypedDict
from unicodedata import combining, normalize

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tracers import LangChainTracer
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langsmith import Client
from langsmith.anonymizer import create_anonymizer

from tools import (
    TELECOM_TOOLS,
    PendingAction,
    ToolCallRecord,
    evaluate_credit_policy,
    evaluate_plan_change_policy,
    inspect_billing,
    inspect_network,
    max_eligible_credit,
)

load_dotenv()

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_LANGSMITH_PROJECT = "AI-Telecom-Support"
PROMPT_VERSION = "v2.1-react-fast"
MAX_REACT_STEPS = 4

pii_anonymizer = create_anonymizer(
    [
        {"pattern": r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b", "replace": "<CPF>"},
        {"pattern": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "replace": "<EMAIL>"},
        {"pattern": r"(?:\+55\s?)?(?:\(?\d{2}\)?\s?)?\d{4,5}-?\d{4}\b", "replace": "<PHONE>"},
    ]
)

_LS_CLIENT: Client | None = None
_LS_API_KEY_CACHED: str | None = None


def _get_secure_tracer() -> tuple[LangChainTracer, Client] | None:
    global _LS_CLIENT, _LS_API_KEY_CACHED
    api_key = os.environ.get("LANGSMITH_API_KEY", "").strip()
    if not api_key:
        return None
    if _LS_CLIENT is None or _LS_API_KEY_CACHED != api_key:
        _LS_CLIENT = Client(api_key=api_key, anonymizer=pii_anonymizer)
        _LS_API_KEY_CACHED = api_key
    project_name = (
        os.environ.get("LANGSMITH_PROJECT", DEFAULT_LANGSMITH_PROJECT).strip()
        or DEFAULT_LANGSMITH_PROJECT
    )
    tracer = LangChainTracer(project_name=project_name, client=_LS_CLIENT)
    return tracer, _LS_CLIENT


class Customer(TypedDict):
    id: str
    name: str
    plan: str
    interests: list[str]
    marketing_opt_in: bool
    invoice_total: str


class AgentState(TypedDict, total=False):
    customer: Customer
    message: str
    lang: Literal["pt", "en"]
    thread_id: str
    enable_hitl: bool
    messages: Annotated[list[dict[str, str]], add]
    intent: Literal["support", "billing", "offer", "faq"]
    fast_path: bool
    step_count: int
    llm_calls: int
    planned_calls: list[dict[str, Any]]
    tool_calls: list[ToolCallRecord]
    pending_approval: PendingAction | None
    status: Literal["completed", "pending_approval"]
    policy_blocked: bool
    resolved_signal: bool
    usage_note: str
    upsell_offer: str | None
    agent_reply: str | None
    reply: str
    handoff: bool
    queue: str | None


USAGE_PROFILES: dict[str, dict[str, str]] = {
    "demo-ana": {
        "pt": "alto consumo de streaming em 4K (85% do pacote atual)",
        "en": "high 4K streaming usage (85% of your current plan)",
    },
    "demo-bruno": {
        "pt": "alto consumo de dados móveis (92% dos 20GB já utilizados)",
        "en": "high mobile data usage (92% of your 20GB already used)",
    },
    "demo-carla": {
        "pt": "uso moderado da fibra (60% da velocidade contratada)",
        "en": "moderate fiber usage (60% of your contracted speed)",
    },
}

GREETING_PHRASES = frozenset(
    {
        "oi",
        "ola",
        "bom dia",
        "boa tarde",
        "boa noite",
        "tudo bem",
        "oi tudo bem",
        "ola tudo bem",
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "hi there",
        "hello there",
    }
)

RESOLUTION_PHRASES = (
    "obrigado",
    "obrigada",
    "valeu",
    "tudo certo",
    "esta tudo bem",
    "ta tudo bem",
    "resolvido",
    "sem problemas",
    "sem problema",
    "nenhum problema",
    "era so isso",
    "so isso",
    "nao preciso de mais nada",
    "perfeito",
    "maravilha",
    "deu certo",
    "thanks",
    "thank you",
    "all good",
    "everything is fine",
    "everything is good",
    "no problem",
    "no issues",
    "no issue",
    "solved",
    "resolved",
    "that is all",
    "thats all",
    "nothing else",
    "im good",
    "works great",
    "all set",
)

CATALOGUE_VERSION = "demo-v1"
OFFERS = (
    ("streaming", "Oferta ficticia: pacote de streaming por R$ 19,90/mes."),
    ("internet", "Oferta ficticia: upgrade de internet por R$ 29,90/mes."),
)

OFFERS_EN = {
    "streaming": "Demo offer: Streaming bundle for R$ 19.90/month.",
    "internet": "Demo offer: High-speed internet upgrade for R$ 29.90/month.",
}


def _norm(text: str) -> str:
    folded = normalize("NFKD", text.strip().casefold())
    return "".join(ch for ch in folded if not combining(ch))


def _matches(text: str, phrases: tuple[str, ...]) -> bool:
    return any(
        re.search(r"\b" + re.escape(p).replace(r"\ ", r"\s+") + r"\b", text) for p in phrases
    )


def is_pure_greeting(message: str) -> bool:
    cleaned = re.sub(r"[^\w\s]", "", _norm(message)).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned in GREETING_PHRASES


def is_resolution_message(message: str) -> bool:
    stripped = message.strip()
    if stripped.endswith("?"):
        return False
    text = _norm(stripped).replace("'", "")
    return _matches(text, RESOLUTION_PHRASES)


def get_usage_note(customer_id: str, lang: Literal["pt", "en"] = "pt") -> str:
    profile = USAGE_PROFILES.get(customer_id)
    if profile:
        return profile.get(lang, profile["pt"])
    return "your recent usage pattern" if lang == "en" else "seu perfil recente de consumo"


@lru_cache(maxsize=32)
def cached_offer(interests: tuple[str, ...], catalogue_version: str) -> str:
    for category, description in OFFERS:
        if category in interests:
            return description
    return "Nao encontrei uma oferta ficticia adequada aos seus interesses."


def get_localized_offer(interests: tuple[str, ...], lang: Literal["pt", "en"] = "pt") -> str:
    pt_offer = cached_offer(interests, CATALOGUE_VERSION)
    if lang != "en":
        return pt_offer
    for category, en_desc in OFFERS_EN.items():
        if category in interests:
            return en_desc
    return "No matching demo offer was found for your interests."


def _get_llm(temperature: float = 0.2) -> ChatOpenAI | None:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
    kwargs: dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "timeout": 20,
        "max_retries": 0,
    }
    if base_url:
        kwargs["base_url"] = base_url
        kwargs["temperature"] = temperature
    else:
        kwargs["store"] = False
        if model.startswith("gpt-6"):
            kwargs["reasoning_effort"] = "none"
        else:
            kwargs["temperature"] = temperature
    return ChatOpenAI(**kwargs)


def _extract_requested_amount(text: str) -> float | None:
    match = re.search(r"(?:r\$\s*|brl\s*|reais\s*)(\d+(?:[.,]\d{1,2})?)", text)
    if not match:
        match = re.search(r"\b(\d+(?:[.,]\d{1,2})?)\s*(?:reais|brl|dollars)\b", text)
    if not match:
        return None
    return float(match.group(1).replace(",", "."))


def _detect_signals(text: str) -> dict[str, bool]:
    return {
        "human": _matches(
            text,
            (
                "atendente",
                "falar com humano",
                "falar com uma pessoa",
                "human",
                "agent",
                "specialist",
                "especialista",
            ),
        ),
        "cancel": _matches(
            text,
            ("cancelar", "cancelamento", "encerrar plano", "cancel", "cancellation"),
        ),
        "tech": _matches(
            text,
            (
                "lenta",
                "lento",
                "sem internet",
                "tecnico",
                "suporte",
                "conexao",
                "caiu",
                "queda",
                "nao funciona",
                "slow",
                "no internet",
                "support",
                "not working",
                "connection",
                "outage",
                "offline",
            ),
        ),
        "refund": _matches(
            text,
            (
                "estorno",
                "reembolso",
                "credito",
                "devolver",
                "ressarcimento",
                "indevida",
                "duplicada",
                "refund",
                "credit",
                "reimburse",
                "overcharge",
                "duplicate",
            ),
        ),
        "billing": _matches(
            text,
            (
                "fatura",
                "boleto",
                "conta",
                "pagamento",
                "cobranca",
                "invoice",
                "bill",
                "billing",
                "payment",
                "charge",
            ),
        ),
        "upgrade_exec": _matches(
            text,
            (
                "ativar upgrade",
                "confirmar upgrade",
                "mudar meu plano agora",
                "activate upgrade",
                "switch my plan now",
                "upgrade my plan now",
            ),
        ),
        "offer": _matches(
            text,
            (
                "oferta",
                "ofertas",
                "desconto",
                "promocao",
                "plano novo",
                "novo plano",
                "contratar",
                "comprar",
                "vendas",
                "offer",
                "offers",
                "discount",
                "promotion",
                "upgrade",
                "new plan",
                "buy",
                "sales",
                "upsell",
            ),
        ),
    }


def _infer_intent(
    message: str, tool_calls: list[ToolCallRecord], handoff: bool, enable_hitl: bool
) -> Literal["support", "billing", "offer", "faq"]:
    tools = {rec["tool"] for rec in tool_calls}
    if handoff or "escalate_to_human" in tools:
        return "support"
    if "apply_bill_credit" in tools or "get_billing_details" in tools:
        if _detect_signals(_norm(message))["cancel"] and enable_hitl:
            return "support"
        return "billing"
    if "change_or_cancel_plan" in tools:
        if _detect_signals(_norm(message))["cancel"]:
            return "support"
        return "offer"
    if "check_network_status" in tools:
        return "support"

    sig = _detect_signals(_norm(message))
    if sig["human"] or sig["cancel"] or (sig["tech"] and not sig["refund"]):
        return "support"
    if sig["refund"] or sig["billing"]:
        return "billing"
    if sig["upgrade_exec"] or sig["offer"]:
        return "offer"
    return "faq"


def _plan_deterministic_tools(state: AgentState) -> list[dict[str, Any]]:
    text = _norm(state["message"])
    sig = _detect_signals(text)
    done_tools = {rec["tool"] for rec in state.get("tool_calls", [])}
    customer = state["customer"]
    enable_hitl = bool(state.get("enable_hitl"))

    if sig["human"]:
        if "escalate_to_human" not in done_tools:
            return [
                {
                    "name": "escalate_to_human",
                    "args": {"reason": "customer_requested_human", "priority": "high"},
                }
            ]
        return []

    if sig["cancel"]:
        if not enable_hitl:
            if "escalate_to_human" not in done_tools:
                return [
                    {
                        "name": "escalate_to_human",
                        "args": {"reason": "retention_and_cancellation", "priority": "high"},
                    }
                ]
            return []
        if "get_billing_details" not in done_tools:
            return [{"name": "get_billing_details", "args": {}}]
        if "change_or_cancel_plan" not in done_tools:
            return [
                {
                    "name": "change_or_cancel_plan",
                    "args": {"action": "cancel", "target_plan": "Cancelado"},
                }
            ]
        return []

    if sig["refund"]:
        prereqs: list[dict[str, Any]] = []
        if "check_network_status" not in done_tools:
            prereqs.append({"name": "check_network_status", "args": {}})
        if "get_billing_details" not in done_tools:
            prereqs.append({"name": "get_billing_details", "args": {}})
        if prereqs:
            return prereqs
        if "apply_bill_credit" not in done_tools:
            asked = _extract_requested_amount(text)
            eligible = max_eligible_credit(customer["id"])
            amount = asked if asked is not None else (eligible if eligible > 0 else 20.0)
            return [
                {
                    "name": "apply_bill_credit",
                    "args": {
                        "amount_brl": amount,
                        "reason": "verified_outage_or_duplicate_charge",
                    },
                }
            ]
        return []

    if sig["tech"]:
        if "check_network_status" not in done_tools:
            return [{"name": "check_network_status", "args": {}}]
        if "escalate_to_human" not in done_tools:
            net = inspect_network(customer["id"])
            prio = "high" if net["line_status"] == "offline_los" else "normal"
            return [
                {
                    "name": "escalate_to_human",
                    "args": {"reason": f"technical_support_{net['line_status']}", "priority": prio},
                }
            ]
        return []

    if sig["billing"]:
        if "get_billing_details" not in done_tools:
            return [{"name": "get_billing_details", "args": {}}]
        return []

    if sig["upgrade_exec"] and enable_hitl:
        if "change_or_cancel_plan" not in done_tools:
            return [
                {
                    "name": "change_or_cancel_plan",
                    "args": {
                        "action": "upgrade",
                        "target_plan": "Fibra 1Gbps + Streaming Demo",
                    },
                }
            ]
        return []

    return []


def _build_react_system_prompt(state: AgentState, grounded_fact: str) -> str:
    customer = state["customer"]
    lang = state.get("lang", "pt")
    tool_summary = json.dumps(state.get("tool_calls", []), ensure_ascii=False)
    upsell_offer = state.get("upsell_offer")
    usage_note = state.get("usage_note") or get_usage_note(customer["id"], lang)

    if lang == "en":
        upsell_rule = (
            f"Customer authorized marketing offers. Naturally include this tailored offer based on {usage_note}: {upsell_offer}"
            if upsell_offer
            else "Do NOT pitch or mention any upsell, upgrade, or promotional offer."
        )
        return (
            "You are a warm, care-first telecom ReAct customer support agent. Respond strictly in English. "
            f"Customer: {customer['name']} | Plan: {customer['plan']} | Invoice: R$ {customer['invoice_total']} | "
            f"Marketing Opt-in (LGPD): {customer.get('marketing_opt_in') is True}. "
            f"Tool results so far: {tool_summary}. "
            f"Verified grounded fact: {grounded_fact} "
            f"{upsell_rule} "
            "Rules: If the user reports a technical issue, outage, billing dispute, refund, or plan change and the needed tool has not run yet, call the appropriate tool. "
            "Otherwise, write the final concise reply (2-3 sentences) grounded strictly in the verified facts. Never invent prices, credits, or plans."
        )

    upsell_rule = (
        f"O cliente autorizou ofertas (LGPD). Inclua naturalmente esta oferta baseada em {usage_note}: {upsell_offer}"
        if upsell_offer
        else "NAO ofereca nem mencione upsell, upgrade ou promocoes agora."
    )
    return (
        "Voce e um agente ReAct acolhedor de atendimento de telecomunicacoes. Responda apenas em portugues do Brasil. "
        f"Cliente: {customer['name']} | Plano: {customer['plan']} | Fatura: R$ {customer['invoice_total']} | "
        f"Opt-in LGPD: {customer.get('marketing_opt_in') is True}. "
        f"Resultados de ferramentas ate agora: {tool_summary}. "
        f"Fato verificado obrigatorio: {grounded_fact} "
        f"{upsell_rule} "
        "Regras: Se o cliente relatar falha tecnica, queda, cobranca, estorno ou troca de plano e a ferramenta ainda nao rodou, chame a ferramenta adequada. "
        "Caso contrario, escreva diretamente a resposta final concisa (2-3 frases) ancorada apenas nos fatos verificados. Nunca invente valores ou planos."
    )


def _compose_grounded_fact(state: AgentState) -> tuple[str, bool, str | None]:
    customer = state["customer"]
    lang = state.get("lang", "pt")
    en = lang == "en"
    pending = state.get("pending_approval")
    records = state.get("tool_calls", [])
    usage_note = get_usage_note(customer["id"], lang)

    if pending:
        summary = pending["summary_en"] if en else pending["summary_pt"]
        fact = (
            f"{customer['name']}, I verified your diagnostics and invoice. Because this action modifies billing or subscription state, human supervisor approval is required: {summary}"
            if en
            else f"{customer['name']}, verifiquei o diagnóstico da linha e sua fatura. Como esta ação altera cobrança ou contrato, aguardo aprovação humana (HITL): {summary}"
        )
        return fact, False, None

    for rec in reversed(records):
        if rec["tool"] == "apply_bill_credit":
            out = rec["output"]
            if rec["status"] == "blocked":
                if out.get("error") == "exceeds_max_cap":
                    fact = (
                        f"{customer['name']}, policy guardrail blocked the requested credit of R$ {out['requested_brl']:.2f} (maximum allowed cap is R$ {out['max_cap_brl']:.2f})."
                        if en
                        else f"{customer['name']}, o guardrail de política bloqueou o crédito de R$ {out['requested_brl']:.2f} (limite máximo permitido é R$ {out['max_cap_brl']:.2f})."
                    )
                else:
                    fact = (
                        f"{customer['name']}, I checked your network and invoice (R$ {customer['invoice_total']}) and found zero outages or duplicate charges, so policy does not authorize a refund."
                        if en
                        else f"{customer['name']}, consultei sua rede e sua fatura de R$ {customer['invoice_total']} e não há quedas nem cobranças indevidas; a política não autoriza estorno."
                    )
                return fact, False, None
            if rec["status"] == "executed":
                cred = out["credited_brl"]
                new_tot = out["new_invoice_total_brl"]
                fact = (
                    f"{customer['name']}, credit of R$ {cred:.2f} applied! Your updated demo invoice total is R$ {new_tot:.2f}."
                    if en
                    else f"{customer['name']}, crédito de R$ {cred:.2f} aplicado com sucesso! Sua fatura fictícia atualizada é de R$ {new_tot:.2f}."
                )
                return fact, False, None

        if rec["tool"] == "change_or_cancel_plan" and rec["status"] == "blocked":
            fact = (
                "Your profile does not authorize promotional upgrades (LGPD). I can still help with support or billing."
                if en
                else "Seu perfil nao autoriza ofertas ou upgrades promocionais (LGPD). Posso ajudar com suporte ou fatura."
            )
            return fact, False, None

    if state.get("handoff"):
        net_rec = next((r for r in records if r["tool"] == "check_network_status"), None)
        note = f" ({net_rec['output']['note_en' if en else 'note_pt']})" if net_rec else ""
        fact = (
            f"{customer['name']}, I'm escalating your request to our specialized human support team right away (simulation){note}."
            if en
            else f"{customer['name']}, vou encaminhar seu pedido ao atendimento especializado (simulacao){note}."
        )
        return fact, False, None

    intent = _infer_intent(
        state["message"], records, bool(state.get("handoff")), bool(state.get("enable_hitl"))
    )
    if intent == "billing":
        bill_rec = next((r for r in records if r["tool"] == "get_billing_details"), None)
        extra = ""
        if bill_rec and bill_rec["output"].get("disputable_charge_brl", 0) > 0:
            extra = (
                f" Note: {bill_rec['output']['dispute_reason_en']}"
                if en
                else f" Observacao: {bill_rec['output']['dispute_reason_pt']}"
            )
        fact = (
            f"{customer['name']}, your current demo invoice is R$ {customer['invoice_total']}.{extra} No real billing system was queried."
            if en
            else f"{customer['name']}, sua fatura ficticia e de R$ {customer['invoice_total']}.{extra} Nenhuma cobranca real foi consultada."
        )
        return fact, False, None

    if intent == "offer":
        if customer.get("marketing_opt_in") is not True:
            fact = (
                "Your profile does not authorize promotional offers (LGPD). I can still help with your plan or support."
                if en
                else "Seu perfil nao autoriza ofertas. Posso ajudar com seu plano ou atendimento."
            )
            return fact, False, None
        offer_txt = get_localized_offer(tuple(sorted(customer["interests"])), lang)
        return offer_txt, False, offer_txt

    resolved = is_resolution_message(state["message"])
    if resolved and customer.get("marketing_opt_in") is True:
        offer_txt = get_localized_offer(tuple(sorted(customer["interests"])), lang)
        fact = (
            f"Glad everything is working well, {customer['name']}! By the way, based on {usage_note}, I'd also like to share a tailored offer: {offer_txt}"
            if en
            else f"Que otimo saber que esta tudo certo, {customer['name']}! Alias, vendo {usage_note}, quero te apresentar uma oferta sob medida: {offer_txt}"
        )
        return fact, True, offer_txt
    if resolved:
        fact = (
            f"Glad everything is working well, {customer['name']}! Feel free to reach out anytime if you need support with your {customer['plan']} plan."
            if en
            else f"Que otimo saber que esta tudo certo, {customer['name']}! Qualquer duvida sobre o seu plano {customer['plan']}, estou por aqui."
        )
        return fact, True, None

    fact = (
        f"Hi, {customer['name']}! Your current demo plan is {customer['plan']}. Is everything working well, or can I help with any issue or your bill?"
        if en
        else f"Oi, {customer['name']}! Seu plano ficticio e {customer['plan']}. Posso ajudar com fatura, ofertas ou atendimento."
    )
    return fact, False, None


def agent_node(state: AgentState) -> dict[str, Any]:
    steps = state.get("step_count", 0)
    llm_calls = state.get("llm_calls", 0)
    records = list(state.get("tool_calls", []))
    message = state["message"]

    # 0.00s Fast-Path: pure greetings & resolution wrap-ups skip LLM completely.
    if steps == 0 and (is_pure_greeting(message) or is_resolution_message(message)):
        return {"planned_calls": [], "fast_path": True, "intent": "faq"}

    if steps >= MAX_REACT_STEPS or state.get("pending_approval"):
        return {"planned_calls": []}

    # Fast deterministic tool planning (0.00s) for explicit telecom workflows.
    planned = _plan_deterministic_tools(state)
    if planned:
        return {"planned_calls": planned, "step_count": steps + 1}

    # Single unified ReAct LLM call: either requests tools OR outputs final reply directly.
    llm = _get_llm(temperature=0.2)
    if llm is None:
        return {"planned_calls": []}

    fact, resolved, upsell_offer = _compose_grounded_fact(state)
    enriched: AgentState = {
        **state,
        "resolved_signal": resolved,
        "upsell_offer": upsell_offer,
    }
    sys_prompt = _build_react_system_prompt(enriched, fact)
    history = (state.get("messages") or [{"role": "user", "content": message}])[-6:]
    lc_messages: list[Any] = [SystemMessage(content=sys_prompt)]
    for item in history:
        role = item.get("role", "user")
        content = item.get("content", "")
        if role == "user":
            lc_messages.append(HumanMessage(content=content))
        else:
            lc_messages.append({"role": role, "content": content})

    # Allow tool calling only when no tools have run yet (e.g. typo or ambiguous query).
    can_bind = llm_calls == 0 and not records and hasattr(llm, "bind_tools")
    runner = llm.bind_tools(TELECOM_TOOLS) if can_bind else llm
    try:
        response = runner.invoke(lc_messages)
    except Exception:
        return {"planned_calls": [], "agent_reply": fact, "llm_calls": llm_calls + 1}

    raw_calls = getattr(response, "tool_calls", None)
    if can_bind and isinstance(raw_calls, list) and raw_calls:
        valid_calls = [
            {"name": c["name"], "args": dict(c.get("args") or {})}
            for c in raw_calls
            if isinstance(c, dict) and c.get("name")
        ]
        if valid_calls:
            return {
                "planned_calls": valid_calls,
                "step_count": steps + 1,
                "llm_calls": llm_calls + 1,
            }

    content = str(getattr(response, "content", "") or "").strip()
    return {
        "planned_calls": [],
        "agent_reply": content or fact,
        "llm_calls": llm_calls + 1,
        "resolved_signal": resolved,
        "upsell_offer": upsell_offer,
    }


def route_after_agent(state: AgentState) -> Literal["tools", "finalize"]:
    return "tools" if state.get("planned_calls") else "finalize"


def tools_node(state: AgentState) -> dict[str, Any]:
    customer = state["customer"]
    cid = customer["id"]
    enable_hitl = bool(state.get("enable_hitl"))
    records = list(state.get("tool_calls", []))
    handoff = bool(state.get("handoff"))
    queue = state.get("queue")
    pending: PendingAction | None = None
    blocked = bool(state.get("policy_blocked"))

    for call in state.get("planned_calls", []):
        name = call["name"]
        args = call.get("args") or {}

        if name == "check_network_status":
            out = inspect_network(cid)
            records.append({"tool": name, "args": args, "status": "executed", "output": out})

        elif name == "get_billing_details":
            out = inspect_billing(cid, customer["invoice_total"])
            records.append({"tool": name, "args": args, "status": "executed", "output": out})

        elif name == "apply_bill_credit":
            amt = float(args.get("amount_brl", 0.0))
            reason = str(args.get("reason", "customer_request"))
            status, out = evaluate_credit_policy(cid, amt, reason, approved=not enable_hitl)
            records.append({"tool": name, "args": args, "status": status, "output": out})
            if status == "blocked":
                blocked = True
            elif status == "pending_approval":
                eff = out["requested_brl"]
                pending = {
                    "action_id": str(uuid.uuid4())[:8],
                    "tool": name,
                    "args": {"amount_brl": eff, "reason": reason},
                    "summary_pt": f"Autorizar estorno/crédito de R$ {eff:.2f} na fatura de {customer['name']}?",
                    "summary_en": f"Approve R$ {eff:.2f} bill credit on {customer['name']}'s invoice?",
                    "risk_level": "high",
                }
                break

        elif name == "change_or_cancel_plan":
            action: Literal["upgrade", "cancel"] = (
                "cancel" if args.get("action") == "cancel" else "upgrade"
            )
            target = str(args.get("target_plan", ""))
            status, out = evaluate_plan_change_policy(
                customer, action, target, approved=not enable_hitl
            )
            records.append({"tool": name, "args": args, "status": status, "output": out})
            if status == "blocked":
                blocked = True
            elif status == "pending_approval":
                pending = {
                    "action_id": str(uuid.uuid4())[:8],
                    "tool": name,
                    "args": {"action": action, "target_plan": out["target_plan"]},
                    "summary_pt": (
                        f"Confirmar cancelamento da assinatura ({customer['plan']}) de {customer['name']}?"
                        if action == "cancel"
                        else f"Confirmar mudança de plano para {out['target_plan']}?"
                    ),
                    "summary_en": (
                        f"Confirm subscription cancellation ({customer['plan']}) for {customer['name']}?"
                        if action == "cancel"
                        else f"Confirm plan upgrade to {out['target_plan']}?"
                    ),
                    "risk_level": "critical" if action == "cancel" else "high",
                }
                break

        elif name == "escalate_to_human":
            handoff = True
            queue = "customer_service"
            out = {
                "escalated": True,
                "queue": queue,
                "priority": args.get("priority", "normal"),
                "reason": args.get("reason", "specialized_support"),
            }
            records.append({"tool": name, "args": args, "status": "executed", "output": out})

    return {
        "tool_calls": records,
        "planned_calls": [],
        "pending_approval": pending,
        "policy_blocked": blocked,
        "handoff": handoff,
        "queue": queue,
    }


def route_after_tools(state: AgentState) -> Literal["agent", "finalize"]:
    if state.get("pending_approval"):
        return "finalize"
    return "agent"


def finalize_node(state: AgentState) -> dict[str, Any]:
    """Pure-Python 0.00s finalizer: zero LLM calls."""
    customer = state["customer"]
    lang = state.get("lang", "pt")
    records = state.get("tool_calls", [])
    usage_note = get_usage_note(customer["id"], lang)
    pending = state.get("pending_approval")
    intent = _infer_intent(
        state["message"], records, bool(state.get("handoff")), bool(state.get("enable_hitl"))
    )

    if state.get("agent_reply") and not pending:
        reply = state["agent_reply"]
        resolved = bool(state.get("resolved_signal"))
        upsell_offer = state.get("upsell_offer")
    else:
        reply, resolved, upsell_offer = _compose_grounded_fact(state)

    status: Literal["completed", "pending_approval"] = (
        "pending_approval" if pending else "completed"
    )
    return {
        "intent": intent,
        "reply": reply,
        "status": status,
        "resolved_signal": resolved,
        "upsell_offer": upsell_offer,
        "usage_note": usage_note,
        "messages": [{"role": "assistant", "content": reply}],
    }


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent)
    builder.add_conditional_edges("tools", route_after_tools)
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=MemorySaver())


graph = build_graph()


def _build_config(
    customer: Customer, tid: str, lang: Literal["pt", "en"]
) -> tuple[dict[str, Any], Client | None]:
    env_name = (
        "prod"
        if os.environ.get("VERCEL_ENV") == "production"
        else (os.environ.get("APP_ENV") or "dev")
    )
    config: dict[str, Any] = {
        "configurable": {"thread_id": tid},
        "tags": ["telecom-support", "react-agent", f"env:{env_name}", f"lang:{lang}", "lgpd:masked"],
        "metadata": {
            "customer_tier": customer["plan"],
            "opt_in_marketing": customer.get("marketing_opt_in") is True,
            "prompt_version": PROMPT_VERSION,
            "router_mode": "react-single-loop",
        },
    }
    tracer_pair = _get_secure_tracer()
    ls_client = None
    if tracer_pair is not None:
        secure_tracer, ls_client = tracer_pair
        config["callbacks"] = [secure_tracer]
    return config, ls_client


def respond(
    customer: Customer,
    message: str,
    thread_id: str | None = None,
    lang: Literal["pt", "en"] = "pt",
    *,
    enable_hitl: bool = False,
) -> AgentState:
    tid = thread_id or str(uuid.uuid4())
    config, ls_client = _build_config(customer, tid, lang)
    try:
        return graph.invoke(
            {
                "customer": customer,
                "message": message,
                "lang": lang,
                "thread_id": tid,
                "enable_hitl": enable_hitl,
                "messages": [{"role": "user", "content": message}],
                "fast_path": False,
                "step_count": 0,
                "llm_calls": 0,
                "planned_calls": [],
                "tool_calls": [],
                "pending_approval": None,
                "status": "completed",
                "policy_blocked": False,
                "handoff": False,
                "queue": None,
                "resolved_signal": False,
                "upsell_offer": None,
                "agent_reply": None,
            },
            config=config,
        )
    finally:
        if ls_client is not None:
            wait_for_all_tracers()
            ls_client.flush()


def resolve_pending_approval(
    customer: Customer,
    thread_id: str,
    approved: bool,
    lang: Literal["pt", "en"] = "pt",
    pending_override: PendingAction | None = None,
) -> AgentState:
    config, ls_client = _build_config(customer, thread_id, lang)
    snapshot = graph.get_state(config)
    saved_values: dict[str, Any] = dict(snapshot.values) if snapshot and snapshot.values else {}
    pending = pending_override or saved_values.get("pending_approval")
    en = lang == "en"

    if not pending:
        msg = (
            "No pending action found for this session."
            if en
            else "Nenhuma ação pendente encontrada para esta sessão."
        )
        return {
            "customer": customer,
            "thread_id": thread_id,
            "lang": lang,
            "intent": saved_values.get("intent", "faq"),
            "status": "completed",
            "pending_approval": None,
            "tool_calls": list(saved_values.get("tool_calls", [])),
            "reply": msg,
            "handoff": False,
            "queue": None,
        }

    records: list[ToolCallRecord] = list(saved_values.get("tool_calls", []))
    tool_name = pending["tool"]
    args = pending["args"]

    if not approved:
        records.append(
            {
                "tool": tool_name,
                "args": args,
                "status": "rejected",
                "output": {"approved_by_human": False, "reason": "supervisor_rejected"},
            }
        )
        reply = (
            f"Supervisor rejected `{tool_name}`. No changes were made to {customer['name']}'s account."
            if en
            else f"Ação `{tool_name}` recusada na revisão humana (HITL). Nenhuma alteração foi aplicada na conta de {customer['name']}."
        )
    elif tool_name == "apply_bill_credit":
        status, out = evaluate_credit_policy(
            customer["id"],
            float(args["amount_brl"]),
            str(args.get("reason", "approved_credit")),
            approved=True,
        )
        records.append({"tool": tool_name, "args": args, "status": status, "output": out})
        reply = (
            f"Approved! R$ {out['credited_brl']:.2f} credit applied to {customer['name']}'s invoice (updated balance: R$ {out['new_invoice_total_brl']:.2f})."
            if en
            else f"Aprovado via HITL! Crédito de R$ {out['credited_brl']:.2f} aplicado na fatura de {customer['name']} (novo saldo fictício: R$ {out['new_invoice_total_brl']:.2f})."
        )
    else:
        act: Literal["upgrade", "cancel"] = (
            "cancel" if args.get("action") == "cancel" else "upgrade"
        )
        status, out = evaluate_plan_change_policy(
            customer, act, str(args.get("target_plan", "")), approved=True
        )
        records.append({"tool": tool_name, "args": args, "status": status, "output": out})
        reply = (
            f"Approved! Subscription updated for {customer['name']}: {out['previous_plan']} → {out['new_plan']}."
            if en
            else f"Aprovado via HITL! Assinatura atualizada para {customer['name']}: {out['previous_plan']} → {out['new_plan']}."
        )

    updated_state: AgentState = {
        "customer": customer,
        "thread_id": thread_id,
        "lang": lang,
        "intent": saved_values.get("intent", "billing"),
        "status": "completed",
        "pending_approval": None,
        "tool_calls": records,
        "reply": reply,
        "handoff": False,
        "queue": None,
        "messages": [{"role": "assistant", "content": reply}],
    }
    try:
        graph.update_state(
            config,
            {
                "pending_approval": None,
                "status": "completed",
                "tool_calls": records,
                "reply": reply,
                "messages": [{"role": "assistant", "content": reply}],
            },
        )
    except Exception:
        pass
    finally:
        if ls_client is not None:
            wait_for_all_tracers()
            ls_client.flush()
    return updated_state
