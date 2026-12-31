# Telecom Multi-Step Autonomous Agent · ReAct, Guardrails, HITL & τ-bench Evals

> **🚀 Live Interactive Studio (PT-BR & EN):**
> **[https://ai-telecom-customer-support.vercel.app](https://ai-telecom-customer-support.vercel.app)**

An end-to-end **Multi-Step Autonomous Telecom Support Agent** built with **LangGraph**, **FastAPI**, **ChatOpenAI (`store=False`)**, **Deterministic Policy Guardrails**, **Human-in-the-Loop (HITL) Approval Gates**, **LGPD PII-Masked LangSmith Tracing**, and a **τ-bench Telecom Evaluation Suite**.

All customer profiles, plans, outages, and invoice amounts are 100% synthetic.

## Key Capabilities

- **Multi-Step ReAct Loop (`graph.py` + `tools.py`):** Chains read-only diagnostic tools (`check_network_status`, `get_billing_details`) before deciding on mutating actions (`apply_bill_credit`, `change_or_cancel_plan`) or specialist handoff (`escalate_to_human`), bounded to `MAX_REACT_STEPS = 4`.
- **Deterministic Policy Guardrails:** Enforced in Python before any account mutation:
  - Blocks refunds when zero network outage and zero billing discrepancy exist (`no_verified_outage_or_overcharge`).
  - Enforces a hard credit cap (`MAX_CREDIT_CAP_BRL = R$ 100.00`).
  - Enforces fail-closed **LGPD marketing consent** (`marketing_opt_in is True`) before accessing the offer cache or allowing promotional upgrades.
- **Human-in-the-Loop (HITL) Approval Gate (`POST /api/approve`):** High-value credits (`> R$ 15.00`) and irreversible plan upgrades/cancellations pause graph execution (`status = "pending_approval"`) and render an interactive **Approve / Reject** supervisor card in the UI.
- **LGPD Observability:** PII-masked `LangChainTracer` (`<CPF>`, `<EMAIL>`, `<PHONE>`), `store=False` on OpenAI requests, and synchronous `wait_for_all_tracers()` + `flush()` for Vercel Serverless.
- **τ-bench Style Agent Evaluation (`eval/tau_telecom_bench.py`):** 12 multi-step telecom scenarios evaluated across $k$ trials (`--trials 5`), reporting **Task Success Rate**, **Tool Selection Accuracy**, **Escalation & HITL Gate Accuracy**, **`Pass@k`**, **`Pass^k`**, and **P50 / P95 Latency**.

## Architecture

```mermaid
flowchart TB
    Client["Two-Panel Studio UI / Webhook"] --> API["FastAPI · /api/chat & /api/approve"]
    API --> CRM["postgres.py · Synthetic Customer Snapshot"]
    CRM --> Agent["graph.py · ReAct Planner (<= 4 steps)"]
    Agent -->|"Tool Calls"| Tools["tools.py · Network / Billing / Credit / Plan / Escalate"]
    Tools --> Guard{"Deterministic Policy Guardrails"}
    Guard -->|"Read-only / Auto <= R$15"| Agent
    Guard -->|"Violation (0 fault / > R$100 / LGPD)"| Blocked["Blocked Observation -> Agent"]
    Guard -->|"High-Risk Credit or Plan Change"| HITL["HITL Gate · pending_approval"]
    HITL -->|"POST /api/approve (Approve / Reject)"| Final["Grounded Synthesis + Care-First Upsell"]
    Blocked --> Final
    Agent -->|"Ready to Reply"| Final
```

## Project Structure

| File | Responsibility |
| --- | --- |
| `tools.py` | 5 telecom tools (`check_network_status`, `get_billing_details`, `apply_bill_credit`, `change_or_cancel_plan`, `escalate_to_human`) + deterministic policy guardrails |
| `graph.py` | Multi-step LangGraph ReAct workflow, `MemorySaver` UUID sessions, HITL pause/resume, and LGPD PII-masked LangSmith tracer |
| `main.py` | FastAPI endpoints (`/`, `/api/chat`, `/api/approve`, `/api/eval`, `/api/customers`, `/api/observability`, `/webhook/demo`, `/health`) |
| `postgres.py` | Synthetic customer profiles, reference DDL, and parameterized `psycopg` adapter |
| `static/index.html` | Bilingual (PT-BR / EN) Studio UI with live tool-call trajectory, HITL Approve/Reject card, ReAct SVG schematic, and τ-bench report viewer |
| `eval/tau_telecom_bench.py` | τ-bench style multi-step benchmark runner (`Task Success`, `Tool F1`, `Escalation/HITL`, `Pass@k`, `Pass^k`) |
| `tests/test_integration.py` | Offline integration test suite covering FastAPI, ReAct multi-step tools, guardrails, HITL approval/rejection, LGPD, and LangSmith masking |

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the two-panel Studio UI.

## Run Tests & τ-bench Evaluation

```powershell
python -m unittest discover -s tests -v
python -m eval.tau_telecom_bench --trials 5
```
