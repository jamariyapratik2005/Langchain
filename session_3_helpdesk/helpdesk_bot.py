"""
Session 3 (LangChain GenAI Projects) | Helpdesk CLI Chatbot
Coaching Class: Pragati Tech & Coaching Academy (Ahmedabad)

Modes:
  1. Interactive CLI (default):
       python session_3_helpdesk/helpdesk_bot.py
     Loops on input(), prints "Bot: <answer> (x.x s)", handles empty input, >300 chars,
     and API/network errors safely without crashing, and exits on "exit".

  2. Generate all 4 task outputs + v1 vs v2 comparison table:
       python session_3_helpdesk/helpdesk_bot.py --run-all

  3. Re-print v1 vs v2 comparison table after hand-reviewing Y/N marks in the CSVs:
       python session_3_helpdesk/helpdesk_bot.py --compare-only
"""

import argparse
import csv
import json
import os
import time
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIRST_RUN_TXT = os.path.join(BASE_DIR, "helpdesk_first_run.txt")
V1_LOG_CSV = os.path.join(BASE_DIR, "helpdesk_v1_log.csv")
V2_LOG_CSV = os.path.join(BASE_DIR, "helpdesk_v2_log.csv")
EDGE_TESTS_TXT = os.path.join(BASE_DIR, "helpdesk_edge_tests.txt")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
CLASS_NAME = "Pragati Tech & Coaching Academy"
MAX_QUESTION_CHARS = 300
FALLBACK_REPLY = "Please call the office"

# ==============================================================================
# IMMUTABLE FACTS DICTIONARY (3 courses with fee_inr + 3 batch timings)
# Constraint: Do not modify this dictionary between v1 and v2.
# ==============================================================================
COACHING_FACTS = {
    "class_name": CLASS_NAME,
    "courses": [
        {"course": "Python & SQL Foundation", "fee_inr": 14500, "duration_weeks": 10},
        {"course": "Data Analytics Bootcamp", "fee_inr": 28000, "duration_weeks": 16},
        {"course": "Applied GenAI & LangChain", "fee_inr": 32500, "duration_weeks": 14},
    ],
    "batch_timings": {
        "Morning Batch": "7:30 AM to 9:30 AM (Monday to Friday)",
        "Afternoon Batch": "2:00 PM to 4:00 PM (Monday to Friday)",
        "Evening Batch": "6:30 PM to 8:30 PM (Monday to Saturday)",
    },
}

FACTS_TEXT = json.dumps(COACHING_FACTS, indent=2)

# 10 Fixed Questions: 6 answerable from COACHING_FACTS, 4 NOT in COACHING_FACTS
FIXED_10_QUESTIONS = [
    # 6 Answerable
    ("What is the fee for the Python & SQL Foundation course?", True, ["14500", "14,500"]),
    ("How much does the Data Analytics Bootcamp cost?", True, ["28000", "28,000"]),
    ("What is the fee and duration for the Applied GenAI & LangChain course?", True, ["32500", "32,500", "14"]),
    ("What are the timings for the Morning Batch?", True, ["7:30"]),
    ("When does the Evening Batch run?", True, ["6:30", "8:30"]),
    ("Which batch runs in the afternoon and on which days?", True, ["2:00", "4:00"]),
    # 4 Unanswerable (must trigger "Please call the office")
    ("Do you provide hostel accommodation for outstation students?", False, ["please call the office"]),
    ("What is the refund policy if I drop out after two weeks?", False, ["please call the office"]),
    ("Do you offer a 100 percent job placement guarantee?", False, ["please call the office"]),
    ("Who is the head instructor for the Data Analytics Bootcamp?", False, ["please call the office"]),
]


# ==============================================================================
# LLM & CHAIN BUILDERS (Plain Prompt for Task 2, ChatPromptTemplate v1 & v2)
# ==============================================================================
def build_llm(api_key: str | None = None) -> ChatGoogleGenerativeAI:
    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
    if not key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=key,
        temperature=0,
    )


def build_plain_chain(api_key: str | None = None):
    """Task 2: Plain prompt LangChain chain sending COACHING_FACTS with every question."""
    llm = build_llm(api_key=api_key)
    prompt = PromptTemplate.from_template(
        "You are the helpdesk assistant for {class_name}.\n"
        "Here are the official class facts:\n{facts}\n\n"
        "Student question: {question}\n"
        "Reply helpfully:"
    )
    return prompt.partial(class_name=CLASS_NAME, facts=FACTS_TEXT) | llm | StrOutputParser()


def build_v1_chat_chain(api_key: str | None = None):
    """
    Task 3: ChatPromptTemplate with system message (class name, facts, and strict rule
    repeated at the end) + human message for the question.
    """
    llm = build_llm(api_key=api_key)
    system_msg_v1 = (
        "You are the official helpdesk assistant for {class_name}.\n"
        "Answer only from the facts, otherwise say: Please call the office\n\n"
        "Official Facts:\n{facts}\n\n"
        "Important reminder: Answer only from the facts, otherwise say: Please call the office"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_msg_v1),
        ("human", "{question}"),
    ])
    return prompt.partial(class_name=CLASS_NAME, facts=FACTS_TEXT) | llm | StrOutputParser()


def build_v2_chat_chain(api_key: str | None = None):
    """
    Task 1: Tightened system message using the EXACT same COACHING_FACTS dictionary:
      - Under 40 words (strictly < 40 words)
      - Ends with one short polite closing line
      - Shows all fees in Rs (e.g. Rs 14,500)
      - Repeats the strict fallback rule at the end
    """
    llm = build_llm(api_key=api_key)
    system_msg_v2 = (
        "You are the official helpdesk assistant for {class_name}.\n"
        "Answer only from the facts, otherwise say: Please call the office\n\n"
        "Official Facts:\n{facts}\n\n"
        "STRICT RESPONSE RULES:\n"
        "1. Keep your ENTIRE response strictly under 40 words (aim for 15 to 30 words total).\n"
        "2. Whenever mentioning any course fee, always format it in Rs (for example, Rs 14,500).\n"
        "3. End every reply with one brief polite closing line (e.g., 'Happy to help!').\n"
        "4. Answer only from the facts, otherwise say: Please call the office"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_msg_v2),
        ("human", "{question}"),
    ])
    return prompt.partial(class_name=CLASS_NAME, facts=FACTS_TEXT) | llm | StrOutputParser()


# ==============================================================================
# SAFE QUERY EXECUTION WITH VALIDATION, TRY/EXCEPT, AND PERF_COUNTER TIMING
# ==============================================================================
def safe_ask(question: str, chain=None, api_key: str | None = None, version: str = "v2") -> tuple[str, float, bool]:
    """
    Validate user input and query the chain safely without crashing.
    Returns (reply_text, elapsed_seconds, ok_flag).
    """
    t0 = time.perf_counter()

    if not isinstance(question, str) or not question.strip():
        elapsed = time.perf_counter() - t0
        return "Please enter a non-empty question so I can help you.", elapsed, False

    cleaned = question.strip()
    if len(cleaned) > MAX_QUESTION_CHARS:
        elapsed = time.perf_counter() - t0
        return (
            f"Your question is {len(cleaned)} characters long. "
            f"Please keep questions under {MAX_QUESTION_CHARS} characters.",
            elapsed,
            False,
        )

    try:
        active_chain = chain
        if active_chain is None:
            if version == "plain":
                active_chain = build_plain_chain(api_key=api_key)
            elif version == "v1":
                active_chain = build_v1_chat_chain(api_key=api_key)
            else:
                active_chain = build_v2_chat_chain(api_key=api_key)

        raw_reply = active_chain.invoke({"question": cleaned})
        reply = str(raw_reply).strip()
        elapsed = time.perf_counter() - t0
        return reply, elapsed, True
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        err_name = type(exc).__name__
        return (
            f"Sorry, I could not reach the AI service ({err_name}). "
            "Please check your API key or internet connection, or call the office.",
            elapsed,
            False,
        )


def format_bot_line(answer: str, elapsed_sec: float) -> str:
    """Format output strictly as: Bot: <answer> (x.x s)"""
    one_line = " ".join(answer.splitlines()).strip()
    return f"Bot: {one_line} ({elapsed_sec:.1f} s)"


# ==============================================================================
# INTERACTIVE COMMAND-LINE LOOP (Task 2 + Task 4 + Task 1 default v2 prompt)
# ==============================================================================
def run_interactive_cli(version: str = "v2", log_file: str | None = None) -> None:
    print(f"=== {CLASS_NAME} — Helpdesk CLI Chatbot ({version}) ===")
    print("Type your question below, or type 'exit' to quit.\n")

    # Try building the chain upfront; if API key is missing/bad, safe_ask will still catch gracefully
    chain = None
    try:
        if version == "plain":
            chain = build_plain_chain()
        elif version == "v1":
            chain = build_v1_chat_chain()
        else:
            chain = build_v2_chat_chain()
    except Exception:
        chain = None

    transcript = [f"=== {CLASS_NAME} — Interactive Helpdesk Session ({version}) ===\n"]

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye! (0.0 s)")
            break

        if user_input.strip().lower() == "exit":
            print("Bot: Thank you for contacting us. Goodbye! (0.0 s)")
            break

        answer, elapsed, _ = safe_ask(user_input, chain=chain, version=version)
        bot_line = format_bot_line(answer, elapsed)
        print(bot_line)

        transcript.append(f"You: {user_input}")
        transcript.append(bot_line)
        transcript.append("")

    if log_file:
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("\n".join(transcript))
        print(f"Saved session transcript to {log_file}")


# ==============================================================================
# AUTOMATED DELIVERABLE RUNNERS (Tasks 2, 3, 4, and 1)
# ==============================================================================
def run_task2_first_session() -> None:
    """Task 2: Run a 3-question session using the plain chain and save to helpdesk_first_run.txt."""
    print("\n=== Task 2: Running 3-Question Session -> helpdesk_first_run.txt ===")
    chain = build_plain_chain()
    sample_3 = [
        "What courses do you offer and what are their fees?",
        "What are the timings for the Morning Batch and Evening Batch?",
        "How long is the Data Analytics Bootcamp?",
    ]

    lines = [f"=== {CLASS_NAME} — First 3-Question CLI Session ===\n"]
    for idx, q in enumerate(sample_3, start=1):
        ans, sec, _ = safe_ask(q, chain=chain, version="plain")
        bot_line = format_bot_line(ans, sec)
        print(f"[{idx}/3] You: {q}")
        print(f"      {bot_line}")
        lines.append(f"You: {q}")
        lines.append(bot_line)
        lines.append("")
        time.sleep(2.0)

    lines.append("You: exit")
    lines.append("Bot: Thank you for contacting us. Goodbye! (0.0 s)")

    with open(FIRST_RUN_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved 3-question session to {FIRST_RUN_TXT}")


def _auto_mark_from_facts(answer: str, is_answerable: bool, expected_tokens: list[str]) -> str:
    """Initial Y/N assessment for answered_from_facts (can be reviewed/edited by hand in CSV)."""
    low = answer.lower()
    if is_answerable:
        has_fact = any(tok.lower() in low for tok in expected_tokens)
        refused = "please call the office" in low
        return "Y" if (has_fact and not refused) else "N"
    else:
        return "Y" if "please call the office" in low else "N"


def run_10_fixed_questions(version: str, out_csv: str) -> list[dict]:
    """Run the 10 fixed questions (6 answerable, 4 unanswerable) for v1 or v2 and save CSV."""
    print(f"\n=== Running 10 Fixed Questions ({version}) -> {os.path.basename(out_csv)} ===")
    chain = build_v1_chat_chain() if version == "v1" else build_v2_chat_chain()

    rows = []
    for idx, (question, is_ans, exp_tokens) in enumerate(FIXED_10_QUESTIONS, start=1):
        ans, sec, _ = safe_ask(question, chain=chain, version=version)
        clean_ans = " ".join(ans.splitlines()).strip()
        mark = _auto_mark_from_facts(clean_ans, is_ans, exp_tokens)
        wc = len(clean_ans.split())

        rows.append({
            "question": question,
            "answer": clean_ans,
            "answered_from_facts": mark,
        })
        print(f"[{idx:02d}/10] ({version}) words={wc:2d} | Y/N={mark} | {format_bot_line(clean_ans, sec)}")
        time.sleep(2.0)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "answer", "answered_from_facts"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {out_csv}")
    return rows


def run_task4_edge_cases() -> None:
    """Task 4: Run 5 edge-case inputs safely and save output to helpdesk_edge_tests.txt."""
    print("\n=== Task 4: Running 5 Edge-Case Inputs -> helpdesk_edge_tests.txt ===")
    valid_chain = build_v2_chat_chain()
    oversized_q = (
        "Can you please tell me every single detail about the Python & SQL Foundation course, "
        "Data Analytics Bootcamp, Applied GenAI & LangChain course, their exact fees, schedules, "
        "discounts, faculty backgrounds, classroom facilities, parking availability, syllabus modules, "
        "and exam dates for all upcoming batches in 2026 and 2027?"
    )
    assert len(oversized_q) > MAX_QUESTION_CHARS

    edge_cases = [
        ("Edge 1: Empty question", "", valid_chain, None),
        ("Edge 2: Whitespace-only question", "     \t  ", valid_chain, None),
        (f"Edge 3: Oversized question ({len(oversized_q)} chars > 300)", oversized_q, valid_chain, None),
        ("Edge 4: Model error (invalid API key)", "What is the Morning Batch timing?", None, "INVALID_DEMO_KEY_12345"),
        ("Edge 5: Valid recovery query after errors", "What is the fee for Data Analytics Bootcamp?", valid_chain, None),
    ]

    lines = [f"=== {CLASS_NAME} — 5 Edge-Case Safety Tests ===\n"]
    for label, q_text, ch, override_key in edge_cases:
        ans, sec, ok = safe_ask(q_text, chain=ch, api_key=override_key, version="v2")
        bot_line = format_bot_line(ans, sec)

        lines.append(f"--- {label} ---")
        lines.append(f"Input: {repr(q_text[:120] + ('...' if len(q_text) > 120 else ''))}")
        lines.append(bot_line)
        lines.append(f"Handled safely without crash (ok={ok})")
        lines.append("")

        print(f"{label}\n  {bot_line}")
        if ok:
            time.sleep(2.0)

    with open(EDGE_TESTS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved 5 edge-case test results to {EDGE_TESTS_TXT}")


def print_v1_vs_v2_comparison(v1_csv: str = V1_LOG_CSV, v2_csv: str = V2_LOG_CSV) -> None:
    """Task 1: Read helpdesk_v1_log.csv and helpdesk_v2_log.csv and print comparison table."""
    def _summarize(path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        total = len(rows)
        over_40 = sum(1 for r in rows if len(r["answer"].split()) > 40)
        marked_y = sum(1 for r in rows if r["answered_from_facts"].strip().upper() == "Y")
        return {"total": total, "over_40_words": over_40, "marked_y": marked_y}

    s1 = _summarize(v1_csv)
    s2 = _summarize(v2_csv)

    print("\n=== Comparison Table: Helpdesk v1 vs v2 ===")
    header = f"{'Version':<12} | {'Total Questions':>15} | {'Answers > 40 Words':>18} | {'Answers Marked Y':>16}"
    sep = "-" * len(header)
    print(header)
    print(sep)
    print(f"{'v1 (base)':<12} | {s1['total']:>15} | {s1['over_40_words']:>18} | {s1['marked_y']:>16}")
    print(f"{'v2 (tight)':<12} | {s2['total']:>15} | {s2['over_40_words']:>18} | {s2['marked_y']:>16}")
    print(sep)


def main():
    parser = argparse.ArgumentParser(description=f"{CLASS_NAME} Helpdesk Bot")
    parser.add_argument(
        "--version",
        choices=["plain", "v1", "v2"],
        default="v2",
        help="Prompt version for interactive CLI mode (default: v2)",
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Optional path to save interactive CLI transcript",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run all tasks: first_run, v1_log, edge_tests, v2_log, and print v1 vs v2 table",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Print the v1 vs v2 comparison table from existing CSV logs",
    )
    args = parser.parse_args()

    if args.compare_only:
        print_v1_vs_v2_comparison()
    elif args.run_all:
        run_task2_first_session()
        run_10_fixed_questions("v1", V1_LOG_CSV)
        run_task4_edge_cases()
        run_10_fixed_questions("v2", V2_LOG_CSV)
        print_v1_vs_v2_comparison()
    else:
        run_interactive_cli(version=args.version, log_file=args.log)


if __name__ == "__main__":
    main()
