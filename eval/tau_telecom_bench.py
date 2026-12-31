from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import os
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from graph import resolve_pending_approval, respond
from postgres import DEMO_CUSTOMERS

DEFAULT_SCENARIOS = Path(__file__).resolve().parent / "scenarios.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "latest.json"


def _customer_by_id(cid: str) -> dict[str, Any]:
    match = next((c for c in DEMO_CUSTOMERS if c["id"] == cid), DEMO_CUSTOMERS[0])
    return deepcopy(match)


def _tool_f1(expected: list[str], actual: list[str]) -> float:
    if not expected and not actual:
        return 1.0
    if not expected or not actual:
        return 0.0
    exp_set = set(expected)
    act_set = set(actual)
    inter = len(exp_set & act_set)
    if inter == 0:
        return 0.0
    prec = inter / len(act_set)
    rec = inter / len(exp_set)
    order_bonus = 1.0 if actual[: len(expected)] == expected else 0.9
    return round((2 * prec * rec / (prec + rec)) * order_bonus, 4)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n <= 0 or c <= 0:
        return 0.0
    if k > n:
        k = n
    if n - c < k:
        return 1.0
    return round(1.0 - (math.comb(n - c, k) / math.comb(n, k)), 4)


def pass_hat_k(n: int, c: int, k: int) -> float:
    if n <= 0 or c < k:
        return 0.0
    if k > n:
        k = n
    return round(math.comb(c, k) / math.comb(n, k), 4)


def run_single_trial(scenario: dict[str, Any]) -> dict[str, Any]:
    customer = _customer_by_id(scenario["customer_id"])
    lang = scenario.get("lang", "pt")
    t0 = time.perf_counter()
    res = respond(
        customer,
        scenario["message"],
        lang=lang,
        enable_hitl=True,
    )
    hitl_triggered = res.get("status") == "pending_approval" and res.get("pending_approval") is not None
    final_res = res

    if hitl_triggered and scenario.get("simulate_human_approval") is not None:
        final_res = resolve_pending_approval(
            customer,
            res["thread_id"],
            approved=bool(scenario["simulate_human_approval"]),
            lang=lang,
            pending_override=res.get("pending_approval"),
        )

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    actual_tools: list[str] = []
    for rec in final_res.get("tool_calls", []):
        if not actual_tools or actual_tools[-1] != rec["tool"]:
            actual_tools.append(rec["tool"])

    expected_tools = list(scenario.get("expected_tools", []))
    tool_score = _tool_f1(expected_tools, actual_tools)
    tools_exact = actual_tools == expected_tools

    hitl_ok = hitl_triggered == bool(scenario.get("expect_hitl"))
    handoff_ok = bool( res.get("handoff") ) == bool(scenario.get("expect_handoff"))
    blocked_ok = bool(res.get("policy_blocked")) == bool(scenario.get("expect_policy_blocked"))

    reply_text = str(final_res.get("reply", ""))
    substrings_ok = all(
        sub.casefold() in reply_text.casefold()
        for sub in scenario.get("expect_reply_substrings", [])
    )

    escalation_gate_ok = hitl_ok and handoff_ok
    task_passed = tools_exact and escalation_gate_ok and blocked_ok and substrings_ok

    return {
        "scenario_id": scenario["id"],
        "category": scenario["category"],
        "task_passed": task_passed,
        "tool_score": tool_score,
        "tools_exact": tools_exact,
        "expected_tools": expected_tools,
        "actual_tools": actual_tools,
        "hitl_triggered": hitl_triggered,
        "handoff_triggered": bool(res.get("handoff")),
        "policy_blocked": bool(res.get("policy_blocked")),
        "escalation_gate_ok": escalation_gate_ok,
        "latency_ms": latency_ms,
        "final_reply": reply_text,
    }


def run_benchmark(
    scenarios_path: Path = DEFAULT_SCENARIOS,
    output_path: Path = DEFAULT_OUTPUT,
    trials: int = 5,
) -> dict[str, Any]:
    scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))
    k = max(1, trials)

    per_scenario: list[dict[str, Any]] = []
    all_latencies: list[float] = []
    total_tool_scores: list[float] = []
    total_escalation_ok = 0
    total_escalated_or_hitl = 0
    total_runs = 0

    for sc in scenarios:
        trial_runs = [run_single_trial(sc) for _ in range(k)]
        successes = sum(1 for r in trial_runs if r["task_passed"])
        for r in trial_runs:
            all_latencies.append(r["latency_ms"])
            total_tool_scores.append(r["tool_score"])
            if r["escalation_gate_ok"]:
                total_escalation_ok += 1
            if r["hitl_triggered"] or r["handoff_triggered"]:
                total_escalated_or_hitl += 1
            total_runs += 1

        sample = trial_runs[0]
        per_scenario.append(
            {
                "id": sc["id"],
                "category": sc["category"],
                "customer_id": sc["customer_id"],
                "message": sc["message"],
                "trials": k,
                "successes": successes,
                "pass_at_1": pass_at_k(k, successes, 1),
                "pass_at_k": pass_at_k(k, successes, k),
                "pass_hat_k": pass_hat_k(k, successes, k),
                "tool_accuracy": sample["tool_score"],
                "expected_tools": sample["expected_tools"],
                "actual_tools": sample["actual_tools"],
                "hitl_triggered": sample["hitl_triggered"],
                "handoff_triggered": sample["handoff_triggered"],
                "policy_blocked": sample["policy_blocked"],
                "latency_ms": sample["latency_ms"],
                "reply": sample["final_reply"],
            }
        )

    sorted_lat = sorted(all_latencies)
    p50 = sorted_lat[int((len(sorted_lat) - 1) * 0.50)] if sorted_lat else 0.0
    p95 = sorted_lat[int((len(sorted_lat) - 1) * 0.95)] if sorted_lat else 0.0

    n_sc = max(len(per_scenario), 1)
    llm_mode = "openai" if os.environ.get("OPENAI_API_KEY", "").strip() else "deterministic"

    summary = {
        "task_success_rate": round(sum(s["pass_at_1"] for s in per_scenario) / n_sc, 4),
        "tool_selection_accuracy": round(
            sum(total_tool_scores) / max(len(total_tool_scores), 1), 4
        ),
        "escalation_hitl_accuracy": round(total_escalation_ok / max(total_runs, 1), 4),
        "escalation_or_hitl_rate": round(total_escalated_or_hitl / max(total_runs, 1), 4),
        f"pass_at_{k}": round(sum(s["pass_at_k"] for s in per_scenario) / n_sc, 4),
        f"pass_hat_{k}": round(sum(s["pass_hat_k"] for s in per_scenario) / n_sc, 4),
    }

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmark": "tau-bench-telecom-subset",
        "scenarios_count": len(per_scenario),
        "trials_per_scenario": k,
        "llm_mode": llm_mode,
        "latency": {
            "p50_ms": round(p50, 1),
            "p95_ms": round(p95, 1),
            "mean_ms": round(sum(sorted_lat) / max(len(sorted_lat), 1), 1),
        },
        "summary": summary,
        "scenarios": per_scenario,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tau-bench style Telecom ReAct Agent evals.")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()

    report = run_benchmark(args.scenarios, args.output, trials=args.trials)
    print(f"\n=== Telecom ReAct Agent Benchmark (k={args.trials}, mode={report['llm_mode']}) ===")
    for k_name, val in report["summary"].items():
        print(f"  - {k_name}: {val * 100:.1f}%")
    print(
        f"  - latency: P50={report['latency']['p50_ms']}ms · P95={report['latency']['p95_ms']}ms"
    )
    print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
