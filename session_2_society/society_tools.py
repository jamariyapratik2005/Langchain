"""
Session 2 (LangChain GenAI Projects) | Task 3
Two LangChain tools for Gulmohar Heights Cooperative Housing Society:
  1. maintenance_calculator(a, b, operation) — adds or multiplies two numbers using explicit arithmetic.
  2. rule_lookup(keyword) — searches a Python dict of 8 society rules by keyword.

Running this script directly tests each tool with 3 inputs and saves results to tool_tests.txt.
"""

import os
from langchain_core.tools import tool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TOOL_TESTS_FILE = os.path.join(BASE_DIR, "tool_tests.txt")
SOCIETY_NAME = "Gulmohar Heights Cooperative Housing Society"

# Dictionary of 8 housing society rules (covering parking, water, visitors, and general bylaws)
SOCIETY_RULES: dict[str, str] = {
    "parking": (
        "Each flat is allotted one covered four-wheeler slot and two two-wheeler slots in the basement; "
        "stickers are mandatory and visitor vehicles must park only in the designated Gate-2 visitor bay."
    ),
    "water": (
        "Municipal drinking water is supplied daily from 6:30 AM to 8:30 AM and 6:00 PM to 7:30 PM; "
        "overhead borewell tanks run 24/7, and washing vehicles with hose pipes is strictly prohibited."
    ),
    "visitors": (
        "All guests, delivery riders, and domestic staff must register at the main security gate via MyGate "
        "with flat-owner approval; overnight visitor parking requires a prior slip from the society office."
    ),
    "maintenance": (
        "Monthly maintenance dues must be paid by the 10th of every month via UPI or cheque; "
        "payments received after the 10th attract a late penalty of Rs 200 per month."
    ),
    "noise": (
        "Quiet hours are strictly enforced from 10:00 PM to 7:00 AM daily; "
        "interior renovation or drilling work is permitted only between 10:00 AM and 6:00 PM on weekdays."
    ),
    "garbage": (
        "Wet and dry household waste must be segregated into green and blue bins and placed outside "
        "before the housekeeping collection round at 8:00 AM sharp."
    ),
    "clubhouse": (
        "The community clubhouse and terrace garden may be booked by residents up to 30 days in advance "
        "for Rs 3,500 per event plus a refundable Rs 2,000 cleaning deposit."
    ),
    "pets": (
        "Pets must be kept on a short leash in lifts and common corridors; owners are responsible for "
        "immediate waste cleanup and must use the designated pet-walk zone behind Block C."
    ),
}


@tool
def maintenance_calculator(a: float, b: float, operation: str) -> str:
    """Add or multiply two numbers ('add' or 'multiply') to compute society maintenance dues."""
    op = str(operation).strip().lower()
    x = float(a)
    y = float(b)

    if op in {"add", "+", "sum", "plus"}:
        res = x + y
        symbol = "+"
    elif op in {"multiply", "mul", "*", "times", "product"}:
        res = x * y
        symbol = "*"
    else:
        return f"Error: Unsupported operation '{operation}'. Use 'add' or 'multiply'."

    def _fmt(val: float) -> str:
        return str(int(val)) if val.is_integer() else f"{val:.2f}"

    return f"{_fmt(x)} {symbol} {_fmt(y)} = {_fmt(res)}"


@tool
def rule_lookup(keyword: str) -> str:
    """Look up housing society rules (parking, water, visitors, maintenance, noise, garbage, clubhouse, pets) by keyword."""
    kw = str(keyword).strip().lower()
    if not kw:
        return "Error: Please provide a non-empty keyword to search society rules."

    # 1. Exact topic key match
    if kw in SOCIETY_RULES:
        return f"[{SOCIETY_NAME} | Rule: {kw}] {SOCIETY_RULES[kw]}"

    # 2. Substring match across keys and rule texts
    matches = []
    for topic, text in SOCIETY_RULES.items():
        if kw in topic.lower() or kw in text.lower():
            matches.append(f"[{topic}] {text}")

    # 3. Token-level fallback for multi-word keywords (e.g. 'visitor parking')
    if not matches:
        tokens = [tok for tok in kw.replace("-", " ").split() if len(tok) >= 3]
        for topic, text in SOCIETY_RULES.items():
            combined = f"{topic} {text}".lower()
            if any(tok in combined for tok in tokens):
                matches.append(f"[{topic}] {text}")

    if not matches:
        available = ", ".join(SOCIETY_RULES.keys())
        return f"No rule found matching '{keyword}'. Available rule topics: {available}."

    return f"{SOCIETY_NAME} matching rules:\n" + "\n".join(matches)


def run_direct_tool_tests() -> None:
    """Test each tool directly with 3 inputs and save all 6 results to tool_tests.txt."""
    calc_cases = [
        {"a": 40, "b": 1500, "operation": "multiply"},
        {"a": 2400, "b": 350, "operation": "add"},
        {"a": 12, "b": 1800, "operation": "multiply"},
    ]

    rule_cases = [
        {"keyword": "parking"},
        {"keyword": "water"},
        {"keyword": "visitors"},
    ]

    lines = [
        f"=== Direct Tool Tests — {SOCIETY_NAME} ===",
        "",
        "--- Tool 1: maintenance_calculator (3 inputs) ---",
    ]

    for idx, inp in enumerate(calc_cases, start=1):
        out = maintenance_calculator.invoke(inp)
        entry = f"[Calc {idx}/3] input={inp} -> output={out}"
        print(entry)
        lines.append(entry)

    lines.append("")
    lines.append("--- Tool 2: rule_lookup (3 inputs) ---")

    for idx, inp in enumerate(rule_cases, start=1):
        out = rule_lookup.invoke(inp)
        entry = f"[Rule {idx}/3] input={inp} -> output={out}"
        print(entry)
        lines.append(entry)

    with open(TOOL_TESTS_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSaved all 6 direct tool test results to {TOOL_TESTS_FILE}")


if __name__ == "__main__":
    run_direct_tool_tests()
