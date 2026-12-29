"""Manual multi-turn demo runner to test OpenAI LLM replies and trace in LangSmith."""

from copy import deepcopy
from graph import respond
from postgres import DEMO_CUSTOMERS


def run_demo() -> None:
    customer = deepcopy(DEMO_CUSTOMERS[0])  # Ana (Fibra 500 Demo, opt-in=True)
    thread_id: str | None = None

    sample_messages = [
        "Oi, tudo bem?",
        "Qual e o valor da minha fatura atual?",
        "Tem alguma oferta ou upgrade para o meu plano?",
    ]

    print(f"Cliente: {customer['name']} | Plano: {customer['plan']} | Opt-in: {customer['marketing_opt_in']}")
    print("-" * 60)

    for turn, message in enumerate(sample_messages, start=1):
        result = respond(customer, message, thread_id=thread_id)
        thread_id = result["thread_id"]
        print(f"Turno {turn} | Usuario: {message}")
        print(f"  thread_id : {thread_id}")
        print(f"  intent    : {result['intent']}")
        print(f"  handoff   : {result['handoff']} (queue={result['queue']})")
        print(f"  reply     : {result['reply']}")
        print("-" * 60)


if __name__ == "__main__":
    run_demo()
