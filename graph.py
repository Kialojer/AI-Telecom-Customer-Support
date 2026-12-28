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
    thread_id: str
    messages: Annotated[list[dict[str, str]], add]
    intent: Literal["support", "billing", "offer", "faq"]
    reply: str
    handoff: bool
    queue: str | None

def _get_openai_client() -> tuple[OpenAI, str] | None:
    """Return an OpenAI client and model name when OPENAI_API_KEY is configured."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    tracing_enabled = os.environ.get("LANGSMITH_TRACING", "").strip().casefold() == "true"
    has_ls_key = bool(os.environ.get("LANGSMITH_API_KEY", "").strip())
    if tracing_enabled and has_ls_key:
        from langsmith.wrappers import wrap_openai
        client = wrap_openai(client)
    return client, model


def classify_intent_with_llm(message: str) -> Literal["support", "billing", "offer", "faq"]:
    """Classify ambiguous user messages with OpenAI when OPENAI_API_KEY is set."""
    cfg = _get_openai_client()
    if cfg is None:
        return "faq"
    client, model = cfg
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
    )
    raw = (response.choices[0].message.content or "").strip().casefold()
    if raw in VALID_INTENTS:
        return raw  # type: ignore[return-value]
    return "faq"


def generate_llm_reply(state: AgentState, grounded_fact: str) -> str:
    """Generate a natural Portuguese reply with OpenAI grounded in deterministic facts.

    Falls back to `grounded_fact` when OPENAI_API_KEY is not configured.
    """
    cfg = _get_openai_client()
    if cfg is None:
        return grounded_fact
    client, model = cfg
    customer = state["customer"]
    system_prompt = (
        "Voce e um assistente de atendimento ao cliente de telecomunicacoes no Brasil, "
        "empatico, claro e objetivo. Responda em portugues. "
        f"Cliente: {customer['name']} | Plano atual: {customer['plan']} | Rota: {state.get('intent', 'faq')}. "
        f"Fato obrigatorio para a resposta: {grounded_fact} "
        "Regras estritas: nunca invente precos, planos ou ofertas; "
        "se o perfil nao autorizar ofertas, nao mencione nenhuma promocao; "
        "mantenha a resposta curta e natural."
    )
    history = state.get("messages") or [{"role": "user", "content": state["message"]}]
    response = client.chat.completions.create(
        model=model,
        temperature=0.3,
        messages=[{"role": "system", "content": system_prompt}, *history],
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
                "falar com humano", "falar com uma pessoa")):
        intent = "support"
    elif matches(("fatura", "boleto", "conta", "pagamento", "cobranca")):
        intent = "billing"
    elif matches(("oferta", "ofertas", "desconto", "promocao", "plano novo",
                  "novo plano", "contratar", "comprar", "vendas")):
        intent = "offer"
    else:
        intent = classify_intent_with_llm(state["message"])
    return {"intent": intent}

def support(state: AgentState) -> dict:
    fact = f"{state['customer']['name']}, vou encaminhar seu pedido ao atendimento especializado (simulacao)."
    reply = generate_llm_reply(state, fact)
    return {
        "reply": reply,
        "messages": [{"role": "assistant", "content": reply}],
        "handoff": True,
        "queue": "customer_service",
    }
def billing(state: AgentState) -> dict:
    customer = state["customer"]
    fact = f"{customer['name']}, sua fatura ficticia e de R$ {customer['invoice_total']}. Nenhuma cobranca real foi consultada."
    reply = generate_llm_reply(state, fact)
    return {"reply": reply, "messages": [{"role": "assistant", "content": reply}]}

CATALOGUE_VERSION = "demo-v1"
OFFERS = (
    ("streaming", "Oferta ficticia: pacote de streaming por R$ 19,90/mes."),
    ("internet", "Oferta ficticia: upgrade de internet por R$ 29,90/mes."),
)

@lru_cache(maxsize=32)
def cached_offer(interests: tuple[str, ...], catalogue_version: str) -> str:
    """Cache non-personal catalogue content only; change version on updates."""
    for category, description in OFFERS:
        if category in interests:
            return description
    return "Nao encontrei uma oferta ficticia adequada aos seus interesses."

def offer(state: AgentState) -> dict:
    customer = state["customer"]
    if customer.get("marketing_opt_in") is not True:
        fact = "Seu perfil nao autoriza ofertas. Posso ajudar com seu plano ou atendimento."
    else:
        fact = cached_offer(tuple(sorted(customer["interests"])), CATALOGUE_VERSION)
    reply = generate_llm_reply(state, fact)
    return {"reply": reply, "messages": [{"role": "assistant", "content": reply}]}

def faq(state: AgentState) -> dict:
    fact = f"Oi, {state['customer']['name']}! Seu plano ficticio e {state['customer']['plan']}. Posso ajudar com fatura, ofertas ou atendimento."
    reply = generate_llm_reply(state, fact)
    return {"reply": reply, "messages": [{"role": "assistant", "content": reply}]}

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

def respond(customer: Customer, message: str, thread_id: str | None = None) -> AgentState:
    """Receive an already loaded customer snapshot; the graph never queries SQL."""
    tid = thread_id or str(uuid.uuid4())
    return graph.invoke(
        {
            "customer": customer,
            "message": message,
            "thread_id": tid,
            "messages": [{"role": "user", "content": message}],
            "handoff": False,
            "queue": None,
        },
        config={"configurable": {"thread_id": tid}},
    )
