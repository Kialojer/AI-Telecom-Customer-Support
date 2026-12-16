"""Small LangGraph portfolio workflow. No database or external API access here."""
#kiarash

import re
import uuid
from functools import lru_cache
from operator import add
from typing import Annotated, Literal, TypedDict
from unicodedata import combining, normalize
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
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
        intent = "faq"
    return {"intent": intent}

def support(state: AgentState) -> dict:
    reply = f"{state['customer']['name']}, vou encaminhar seu pedido ao atendimento especializado (simulacao)."
    return {
        "reply": reply,
        "messages": [{"role": "assistant", "content": reply}],
        "handoff": True,
        "queue": "customer_service",
    }
def billing(state: AgentState) -> dict:
    customer = state["customer"]
    reply = f"{customer['name']}, sua fatura ficticia e de R$ {customer['invoice_total']}. Nenhuma cobranca real foi consultada."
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
        reply = "Seu perfil nao autoriza ofertas. Posso ajudar com seu plano ou atendimento."
    else:
        reply = cached_offer(tuple(sorted(customer["interests"])), CATALOGUE_VERSION)
    return {"reply": reply, "messages": [{"role": "assistant", "content": reply}]}

def faq(state: AgentState) -> dict:
    reply = f"Oi, {state['customer']['name']}! Seu plano ficticio e {state['customer']['plan']}. Posso ajudar com fatura, ofertas ou atendimento."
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
