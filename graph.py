"""LangGraph telecom support workflow with OpenAI LLM and deterministic guardrails."""
#kiarash

import os
import re
import uuid
from functools import lru_cache
from operator import add
from typing import Annotated, Literal, TypedDict
from unicodedata import combining, normalize
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

load_dotenv()

if os.environ.get("LANGSMITH_TRACING", "").strip().casefold() == "true" and os.environ.get("LANGSMITH_API_KEY", "").strip():
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_API_KEY", os.environ["LANGSMITH_API_KEY"].strip())
    os.environ.setdefault("LANGCHAIN_CALLBACKS_BACKGROUND", "false")

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
VALID_INTENTS = ("support", "billing", "offer", "faq")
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
    messages: Annotated[list[dict[str, str]], add]
    intent: Literal["support", "billing", "offer", "faq"]
    resolved_signal: bool
    usage_note: str
    upsell_offer: str | None
    reply: str
    handoff: bool
    queue: str | None

def _langsmith_enabled() -> bool:
    tracing_enabled = os.environ.get("LANGSMITH_TRACING", "").strip().casefold() == "true"
    has_ls_key = bool(os.environ.get("LANGSMITH_API_KEY", "").strip())
    return tracing_enabled and has_ls_key


def _flush_langsmith() -> None:
    """Flush LangSmith traces synchronously before serverless containers freeze."""
    if not _langsmith_enabled():
        return
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers
        wait_for_all_tracers()
    except Exception:
        pass
    try:
        from langsmith import get_tracing_context
        ctx = get_tracing_context()
        client = ctx.get("client")
        if client is not None and hasattr(client, "flush"):
            client.flush()
    except Exception:
        pass


def _get_openai_client() -> tuple[OpenAI, str, bool] | None:
    """Return (OpenAI client, model, is_hosted_openai) when OPENAI_API_KEY is configured."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    if _langsmith_enabled():
        from langsmith.wrappers import wrap_openai
        client = wrap_openai(client)
    return client, model, base_url is None


def classify_intent_with_llm(message: str) -> Literal["support", "billing", "offer", "faq"]:
    """Classify ambiguous user messages with OpenAI when OPENAI_API_KEY is set."""
    cfg = _get_openai_client()
    if cfg is None:
        return "faq"
    client, model, is_hosted = cfg
    kwargs = {"store": True} if is_hosted else {}
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Classifique a mensagem de um cliente de telecomunicacoes em exatamente uma palavra: "
                    "support (problema tecnico, internet lenta, cancelamento, falar com humano), "
                    "billing (fatura, boleto, pagamento, cobranca), "
                    "offer (ofertas, promocoes, contratar/mudar plano, upsell) ou "
                    "faq (saudacao ou duvidas gerais). Responda apenas a palavra da categoria."
                ),
            },
            {"role": "user", "content": message},
        ],
        **kwargs,
    )
    raw = (response.choices[0].message.content or "").strip().casefold()
    if raw in VALID_INTENTS:
        return raw  # type: ignore[return-value]
    return "faq"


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

RESOLUTION_PHRASES = (
    "obrigado", "obrigada", "valeu", "tudo certo", "esta tudo bem", "ta tudo bem",
    "resolvido", "sem problemas", "sem problema", "nenhum problema", "era so isso",
    "so isso", "nao preciso de mais nada", "perfeito", "maravilha", "deu certo",
    "thanks", "thank you", "all good", "everything is fine", "everything is good",
    "no problem", "no issues", "no issue", "solved", "resolved", "that is all",
    "thats all", "nothing else", "im good", "works great", "all set",
)


def is_resolution_message(message: str) -> bool:
    """Detect when the customer confirms no issues or that their need is resolved."""
    stripped = message.strip()
    if stripped.endswith("?"):
        return False
    text = normalize("NFKD", stripped.casefold())
    text = "".join(char for char in text if not combining(char))
    text = text.replace("'", "")
    return any(
        re.search(r"\b" + re.escape(phrase).replace(r"\ ", r"\s+") + r"\b", text)
        for phrase in RESOLUTION_PHRASES
    )


def get_usage_note(customer_id: str, lang: Literal["pt", "en"] = "pt") -> str:
    profile = USAGE_PROFILES.get(customer_id)
    if profile:
        return profile.get(lang, profile["pt"])
    return (
        "your recent usage pattern"
        if lang == "en"
        else "seu perfil recente de consumo"
    )


def generate_llm_reply(state: AgentState, grounded_fact: str) -> str:
    """Generate a natural, dynamic reply with OpenAI grounded in deterministic facts.

    Falls back to `grounded_fact` when OPENAI_API_KEY is not configured.
    """
    cfg = _get_openai_client()
    if cfg is None:
        return grounded_fact
    client, model, is_hosted = cfg
    customer = state["customer"]
    lang = state.get("lang", "pt")
    lang_instruction = (
        "Respond naturally in English."
        if lang == "en"
        else "Responda de forma natural e acolhedora em portugues do Brasil."
    )
    upsell_offer = state.get("upsell_offer")
    usage_note = state.get("usage_note") or get_usage_note(customer["id"], lang)
    if upsell_offer:
        upsell_rule = (
            f"The customer's issue is resolved or they asked for offers, and marketing opt-in is authorized. "
            f"Warmly wrap up and naturally add: 'By the way, based on your usage ({usage_note}), I'd also like to share a tailored offer: {upsell_offer}'."
            if lang == "en"
            else f"O cliente confirmou que esta tudo certo ou pediu ofertas, e possui opt-in autorizado. "
            f"Feche de forma acolhedora e diga naturalmente: 'Aliás, olhando o seu perfil de consumo ({usage_note}), queria te apresentar uma oferta sob medida: {upsell_offer}'."
        )
    else:
        upsell_rule = (
            "IMPORTANT: Do NOT pitch or mention any upsell, upgrade, or promotional offer right now. "
            "Focus strictly on welcoming/helping the customer first and ask if everything is working well or if they need anything else."
        )
    system_prompt = (
        "You are a warm, empathetic, care-first telecom customer support AI agent. "
        f"{lang_instruction} "
        f"Customer: {customer['name']} | Current Plan: {customer['plan']} | "
        f"Invoice: R$ {customer['invoice_total']} | Route: {state.get('intent', 'faq')}. "
        f"Mandatory grounded fact to include accurately: {grounded_fact} "
        f"{upsell_rule} "
        "Strict rules: NEVER invent prices, discounts, or plans outside the grounded fact; "
        "keep the response concise (2-3 sentences)."
    )
    history = state.get("messages") or [{"role": "user", "content": state["message"]}]
    kwargs = {"store": True} if is_hosted else {}
    response = client.chat.completions.create(
        model=model,
        temperature=0.4,
        messages=[{"role": "system", "content": system_prompt}, *history],
        **kwargs,
    )
    content = (response.choices[0].message.content or "").strip()
    return content or grounded_fact


def classify(state: AgentState) -> dict:
    text = normalize("NFKD", state["message"].casefold())
    text = "".join(char for char in text if not combining(char))
    def matches(phrases: tuple[str, ...]) -> bool:
        return any(re.search(r"\b" + re.escape(phrase).replace(r"\ ", r"\s+") + r"\b", text)
                   for phrase in phrases)

    if matches(("lenta", "lento", "sem internet", "tecnico", "atendente",
                "cancelar", "cancelamento", "suporte", "conexao", "nao funciona",
                "falar com humano", "falar com uma pessoa",
                "slow", "no internet", "support", "cancel", "cancellation",
                "human", "agent", "not working", "connection", "outage")):
        intent = "support"
    elif matches(("fatura", "boleto", "conta", "pagamento", "cobranca",
                  "invoice", "bill", "billing", "payment", "charge")):
        intent = "billing"
    elif matches(("oferta", "ofertas", "desconto", "promocao", "plano novo",
                  "novo plano", "contratar", "comprar", "vendas",
                  "offer", "offers", "discount", "promotion", "upgrade",
                  "new plan", "buy", "sales", "upsell")):
        intent = "offer"
    else:
        intent = classify_intent_with_llm(state["message"])
    return {"intent": intent}

def support(state: AgentState) -> dict:
    name = state["customer"]["name"]
    if state.get("lang") == "en":
        fact = f"{name}, I'm escalating your request to our specialized human support team right away (simulation)."
    else:
        fact = f"{name}, vou encaminhar seu pedido ao atendimento especializado (simulacao)."
    reply = generate_llm_reply(state, fact)
    return {
        "reply": reply,
        "messages": [{"role": "assistant", "content": reply}],
        "handoff": True,
        "queue": "customer_service",
    }
def billing(state: AgentState) -> dict:
    customer = state["customer"]
    if state.get("lang") == "en":
        fact = f"{customer['name']}, your current demo invoice is R$ {customer['invoice_total']}. No real billing system was queried."
    else:
        fact = f"{customer['name']}, sua fatura ficticia e de R$ {customer['invoice_total']}. Nenhuma cobranca real foi consultada."
    reply = generate_llm_reply(state, fact)
    return {"reply": reply, "messages": [{"role": "assistant", "content": reply}]}

CATALOGUE_VERSION = "demo-v1"
OFFERS = (
    ("streaming", "Oferta ficticia: pacote de streaming por R$ 19,90/mes."),
    ("internet", "Oferta ficticia: upgrade de internet por R$ 29,90/mes."),
)

OFFERS_EN = {
    "streaming": "Demo offer: Streaming bundle for R$ 19.90/month.",
    "internet": "Demo offer: High-speed internet upgrade for R$ 29.90/month.",
}

@lru_cache(maxsize=32)
def cached_offer(interests: tuple[str, ...], catalogue_version: str) -> str:
    """Cache non-personal catalogue content only; change version on updates."""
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

def offer(state: AgentState) -> dict:
    customer = state["customer"]
    lang = state.get("lang", "pt")
    usage_note = get_usage_note(customer["id"], lang)
    if customer.get("marketing_opt_in") is not True:
        fact = (
            "Your profile does not authorize promotional offers (LGPD). I can still help with your plan or support."
            if lang == "en"
            else "Seu perfil nao autoriza ofertas. Posso ajudar com seu plano ou atendimento."
        )
        upsell_offer = None
    else:
        fact = get_localized_offer(tuple(sorted(customer["interests"])), lang)
        upsell_offer = fact
    enriched_state = {**state, "upsell_offer": upsell_offer, "usage_note": usage_note}
    reply = generate_llm_reply(enriched_state, fact)
    return {
        "reply": reply,
        "upsell_offer": upsell_offer,
        "usage_note": usage_note,
        "messages": [{"role": "assistant", "content": reply}],
    }

def faq(state: AgentState) -> dict:
    customer = state["customer"]
    lang = state.get("lang", "pt")
    resolved = is_resolution_message(state["message"])
    usage_note = get_usage_note(customer["id"], lang)
    upsell_offer = None

    if resolved and customer.get("marketing_opt_in") is True:
        upsell_offer = get_localized_offer(tuple(sorted(customer["interests"])), lang)
        if lang == "en":
            fact = (
                f"Glad everything is working well, {customer['name']}! "
                f"By the way, based on {usage_note}, I'd also like to share a tailored offer: {upsell_offer}"
            )
        else:
            fact = (
                f"Que otimo saber que esta tudo certo, {customer['name']}! "
                f"Alias, vendo {usage_note}, quero te apresentar uma oferta sob medida: {upsell_offer}"
            )
    elif resolved:
        if lang == "en":
            fact = f"Glad everything is working well, {customer['name']}! Feel free to reach out anytime if you need support with your {customer['plan']} plan."
        else:
            fact = f"Que otimo saber que esta tudo certo, {customer['name']}! Qualquer duvida sobre o seu plano {customer['plan']}, estou por aqui."
    elif lang == "en":
        fact = f"Hi, {customer['name']}! Your current demo plan is {customer['plan']}. Is everything working well, or can I help with any issue or your bill?"
    else:
        fact = f"Oi, {customer['name']}! Seu plano ficticio e {customer['plan']}. Posso ajudar com fatura, ofertas ou atendimento."

    enriched_state = {
        **state,
        "resolved_signal": resolved,
        "upsell_offer": upsell_offer,
        "usage_note": usage_note,
    }
    reply = generate_llm_reply(enriched_state, fact)
    return {
        "reply": reply,
        "resolved_signal": resolved,
        "upsell_offer": upsell_offer,
        "usage_note": usage_note,
        "messages": [{"role": "assistant", "content": reply}],
    }

def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("classify", classify)
    for name, handler in (("support", support), ("billing", billing), ("offer", offer), ("faq", faq)):
        builder.add_node(name, handler)
        builder.add_edge(name, END)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", lambda state: state["intent"],
    {name: name for name in ("support", "billing", "offer", "faq")})
    return builder.compile(checkpointer=MemorySaver())

graph = build_graph()

def respond(
    customer: Customer,
    message: str,
    thread_id: str | None = None,
    lang: Literal["pt", "en"] = "pt",
) -> AgentState:
    """Receive an already loaded customer snapshot; the graph never queries SQL."""
    tid = thread_id or str(uuid.uuid4())
    try:
        return graph.invoke(
            {
                "customer": customer,
                "message": message,
                "lang": lang,
                "thread_id": tid,
                "messages": [{"role": "user", "content": message}],
                "handoff": False,
                "queue": None,
                "resolved_signal": False,
                "upsell_offer": None,
            },
            config={"configurable": {"thread_id": tid}},
        )
    finally:
        _flush_langsmith()
