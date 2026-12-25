"""
Session 4 (LangChain GenAI Projects) | Helpdesk Bot with Memory & Custom Fee Tool
Coaching Class: Pragati Tech & Coaching Academy (Ahmedabad)
Constraints: No vector database, no Streamlit, API key read only from GEMINI_API_KEY env var.

Usage:
  1. Run all Session 4 tasks (Tasks 1, 2, 3 asserts, and Task 4):
       python session_4_fee_tool/helpdesk_bot.py --run-all

  2. Interactive CLI mode (remembers last 6 messages + uses calculate_fee tool):
       python session_4_fee_tool/helpdesk_bot.py
"""

import argparse
import csv
import json
import os
import re
import time
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from fee_tool import (
    CLASS_NAME,
    COACHING_FACTS,
    calculate_fee,
    calculate_fee_langchain_tool,
)
from test_fee_tool import run_tests as run_fee_tool_asserts

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_CHAT_TXT = os.path.join(BASE_DIR, "memory_chat.txt")
MEMORY_COMPARISON_CSV = os.path.join(BASE_DIR, "memory_comparison.csv")
TOOL_CHAT_LOG_CSV = os.path.join(BASE_DIR, "tool_chat_log.csv")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_QUESTION_CHARS = 300
FACTS_JSON = json.dumps(COACHING_FACTS, indent=2)

BASE_SYSTEM_PROMPT = (
    f"You are the official helpdesk assistant for {CLASS_NAME}.\n"
    "Answer questions using the class facts below and the conversation history.\n"
    "If a fact is not in the class facts or conversation history, say: Please call the office.\n"
    "Keep replies concise (under 40 words), show fees in Rs, and end with one short polite closing line.\n\n"
    f"Official Class Facts:\n{FACTS_JSON}"
)

TOOL_SYSTEM_PROMPT = (
    f"You are the official helpdesk assistant for {CLASS_NAME}.\n"
    "Official Class Facts:\n"
    f"{FACTS_JSON}\n\n"
    "STRICT TOOL RULES:\n"
    "1. Whenever a user asks to calculate a course fee for a number of months and/or siblings, "
    "you MUST call the `calculate_fee` tool and report its exact Rs total — NEVER compute the arithmetic yourself.\n"
    "2. For general questions (batch timings, course list, or office policies) that do NOT require "
    "computing a multi-month or discounted fee, answer directly from the Official Class Facts without calling any tool.\n"
    "3. If a question cannot be answered from the facts or tool, say: Please call the office."
)


def build_llm(with_tools: bool = False):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=0,
    )
    if with_tools:
        return llm.bind_tools([calculate_fee_langchain_tool])
    return llm


def extract_text(content) -> str:
    """Safely convert LangChain message content (str or list of parts) into plain text."""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return " ".join(parts).strip()
    return str(content).strip()


# ==============================================================================
# MEMORY-ENABLED CHATBOT CLASS (Supports last_6_messages and full_history)
# ==============================================================================
class MemoryHelpdeskBot:
    def __init__(self, memory_type: str = "last_6_messages", use_fee_tool: bool = False):
        if memory_type not in {"last_6_messages", "full_history"}:
            raise ValueError("memory_type must be 'last_6_messages' or 'full_history'")
        self.memory_type = memory_type
        self.use_fee_tool = use_fee_tool
        self.llm = build_llm(with_tools=use_fee_tool)
        self.system_prompt = TOOL_SYSTEM_PROMPT if use_fee_tool else BASE_SYSTEM_PROMPT
        self.history: list = []  # Stores alternating HumanMessage / AIMessage

    def _windowed_history(self) -> list:
        if self.memory_type == "last_6_messages":
            return self.history[-6:]
        return list(self.history)

    def ask(self, user_text: str) -> dict:
        """
        Send one user turn to the model with configured memory window and optional calculate_fee tool.
        Returns dict with: answer, elapsed_sec, messages_sent, tool_called, tool_calls.
        """
        t0 = time.perf_counter()

        if not isinstance(user_text, str) or not user_text.strip():
            return {
                "answer": "Please enter a non-empty question so I can assist you.",
                "elapsed_sec": time.perf_counter() - t0,
                "messages_sent": 0,
                "tool_called": "N",
                "tool_calls": [],
            }

        cleaned = user_text.strip()
        if len(cleaned) > MAX_QUESTION_CHARS:
            return {
                "answer": f"Please keep your question under {MAX_QUESTION_CHARS} characters.",
                "elapsed_sec": time.perf_counter() - t0,
                "messages_sent": 0,
                "tool_called": "N",
                "tool_calls": [],
            }

        history_slice = self._windowed_history()
        messages = [
            SystemMessage(content=self.system_prompt),
            *history_slice,
            HumanMessage(content=cleaned),
        ]
        messages_sent_count = len(messages)

        tool_calls_trace = []
        try:
            response = self.llm.invoke(messages)

            # Execute tool call(s) if the model invokes calculate_fee
            if self.use_fee_tool and getattr(response, "tool_calls", None):
                messages.append(response)
                for tc in response.tool_calls:
                    t_name = tc.get("name", "")
                    t_args = tc.get("args", {}) or {}
                    tc_id = tc.get("id", "call_1")

                    if t_name == "calculate_fee":
                        t_out = calculate_fee_langchain_tool.invoke(t_args)
                    else:
                        t_out = f"Error: Unknown tool '{t_name}'."

                    tool_calls_trace.append({
                        "tool": t_name,
                        "args": t_args,
                        "output": t_out,
                    })
                    messages.append(ToolMessage(content=str(t_out), tool_call_id=tc_id))

                # Second LLM turn to synthesize the tool output into a natural reply
                final_response = self.llm.invoke(messages)
                answer_text = extract_text(final_response.content)
            else:
                answer_text = extract_text(response.content)

            # Save Human + AI turn into conversation history
            self.history.append(HumanMessage(content=cleaned))
            self.history.append(AIMessage(content=answer_text))

            elapsed = time.perf_counter() - t0
            return {
                "answer": answer_text,
                "elapsed_sec": elapsed,
                "messages_sent": messages_sent_count,
                "tool_called": "Y" if tool_calls_trace else "N",
                "tool_calls": tool_calls_trace,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            return {
                "answer": f"Sorry, an error occurred ({type(exc).__name__}). Please call the office.",
                "elapsed_sec": elapsed,
                "messages_sent": messages_sent_count,
                "tool_called": "N",
                "tool_calls": [],
            }


# ==============================================================================
# TASK 1: 4-Turn Memory Chat (Last 6 Messages) -> memory_chat.txt
# ==============================================================================
def run_task1_memory_chat() -> None:
    print("\n=== Task 1: 4-Turn Chat with Last-6-Messages Memory -> memory_chat.txt ===")
    bot = MemoryHelpdeskBot(memory_type="last_6_messages", use_fee_tool=False)

    turns_4 = [
        "Tell me about the Morning Batch for the Data Analytics Bootcamp.",
        "Which days of the week does that batch run?",
        "What about the evening batch?",
        "And its fee?",
    ]

    lines = [
        f"=== {CLASS_NAME} — 4-Turn Conversation Memory Chat (Last 6 Messages) ===",
        "",
    ]

    for idx, q in enumerate(turns_4, start=1):
        res = bot.ask(q)
        bot_line = f"Bot: {' '.join(res['answer'].splitlines())} ({res['elapsed_sec']:.1f} s)"
        print(f"Turn {idx} You: {q}")
        print(f"Turn {idx} {bot_line} [messages_sent={res['messages_sent']}]")

        lines.append(f"--- Turn {idx} (messages_sent={res['messages_sent']}) ---")
        lines.append(f"You: {q}")
        lines.append(bot_line)
        lines.append("")
        time.sleep(2.0)

    with open(MEMORY_CHAT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved 4-turn memory chat to {MEMORY_CHAT_TXT}")


# ==============================================================================
# TASK 2: 12-Turn Memory Comparison (last_6_messages vs full_history)
# ==============================================================================
def run_task2_memory_comparison() -> None:
    print("\n=== Task 2: 12-Turn Memory Comparison -> memory_comparison.csv ===")

    # Single shared list of 12 messages so both memory types receive identical input
    scripted_12_turns = [
        "Hi, my child is in class 9 and wants to join your coaching academy.",
        "What courses do you offer?",
        "What is the monthly fee for Python & SQL Foundation?",
        "What is the monthly fee for Data Analytics Bootcamp?",
        "What is the monthly fee for Applied GenAI & LangChain?",
        "What are the Morning Batch timings?",
        "What are the Afternoon Batch timings?",
        "What are the Evening Batch timings?",
        "What is the recommended duration for Data Analytics Bootcamp?",
        "Do you give a discount if a sibling is already enrolled?",
        "Is there an extra discount for enrolling for 3 or more months?",
        "Which class is my child in?",
    ]
    assert len(scripted_12_turns) == 12

    comparison_rows = []

    for mem_type in ["last_6_messages", "full_history"]:
        print(f"\n--- Running 12 turns with memory_type='{mem_type}' ---")
        bot = MemoryHelpdeskBot(memory_type=mem_type, use_fee_tool=False)
        turn_12_res = None

        for t_idx, msg in enumerate(scripted_12_turns, start=1):
            res = bot.ask(msg)
            if t_idx in (1, 12):
                print(
                    f"  [Turn {t_idx:02d}] msgs_sent={res['messages_sent']:2d} | "
                    f"Q: {msg} -> A: {' '.join(res['answer'].splitlines())[:110]}"
                )
            else:
                print(f"  [Turn {t_idx:02d}] msgs_sent={res['messages_sent']:2d} | ok")
            turn_12_res = res
            time.sleep(1.8)

        ans12 = " ".join(turn_12_res["answer"].splitlines()).strip()
        recalled = "Y" if re.search(r"\b(class\s*9|9th|grade\s*9|ninth|9)\b", ans12, re.IGNORECASE) else "N"

        comparison_rows.append({
            "memory_type": mem_type,
            "recalled_class": recalled,
            "messages_sent_turn_12": turn_12_res["messages_sent"],
            "turn_12_answer": ans12,
        })

    with open(MEMORY_COMPARISON_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["memory_type", "recalled_class", "messages_sent_turn_12", "turn_12_answer"],
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    print("\n=== Memory Comparison Summary ===")
    for r in comparison_rows:
        print(
            f"  {r['memory_type']:16s} | recalled_class={r['recalled_class']} | "
            f"messages_sent_turn_12={r['messages_sent_turn_12']}"
        )
    print(f"Saved comparison to {MEMORY_COMPARISON_CSV}")


# ==============================================================================
# TASK 4: Tool-Connected Chatbot (6 Questions: 3 Fee + 3 General) -> tool_chat_log.csv
# ==============================================================================
def run_task4_tool_chat() -> None:
    print("\n=== Task 4: 6-Question Tool-Connected Chat -> tool_chat_log.csv ===")

    # 3 fee calculation questions (with months and siblings) + 3 general questions
    questions_6 = [
        (
            "Calculate the total fee for Python & SQL Foundation for 4 months with 1 sibling enrolled.",
            calculate_fee("Python & SQL Foundation", 4, 1),
        ),
        (
            "How much will Data Analytics Bootcamp cost for 3 months if 2 siblings are enrolled?",
            calculate_fee("Data Analytics Bootcamp", 3, 2),
        ),
        (
            "What is the total fee for Applied GenAI & LangChain for 3 months with 0 siblings enrolled?",
            calculate_fee("Applied GenAI & LangChain", 3, 0),
        ),
        (
            "What are the Evening Batch timings?",
            None,
        ),
        (
            "Which three courses does Pragati Tech & Coaching Academy offer?",
            None,
        ),
        (
            "Do you provide hostel facilities for outstation students?",
            None,
        ),
    ]

    log_rows = []
    exact_matches = 0
    fee_questions_total = 0

    for idx, (question, expected_total) in enumerate(questions_6, start=1):
        # Fresh bot per test question so prior turns don't interfere with tool decision
        bot = MemoryHelpdeskBot(memory_type="last_6_messages", use_fee_tool=True)
        res = bot.ask(question)
        clean_ans = " ".join(res["answer"].splitlines()).strip()

        if expected_total is not None:
            fee_questions_total += 1
            normalized_ans = clean_ans.replace(",", "")
            matched = str(expected_total) in normalized_ans
            if matched:
                exact_matches += 1
            match_str = "Y" if matched else "N"
            exp_str = str(expected_total)
        else:
            match_str = "N/A"
            exp_str = ""

        log_rows.append({
            "question": question,
            "tool_called": res["tool_called"],
            "answer": clean_ans,
            "expected_total_inr": exp_str,
            "matches_function": match_str,
        })

        print(
            f"[{idx}/6] tool_called={res['tool_called']} | expected={exp_str or 'N/A':6s} | "
            f"match={match_str:3s} | A: {clean_ans[:100]}"
        )
        time.sleep(2.5)

    with open(TOOL_CHAT_LOG_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question", "tool_called", "answer", "expected_total_inr", "matches_function"],
        )
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\nExact fee tool matches: {exact_matches}/{fee_questions_total}")
    print(f"Saved 6-question tool log to {TOOL_CHAT_LOG_CSV}")


# ==============================================================================
# INTERACTIVE CLI MODE
# ==============================================================================
def run_interactive_cli() -> None:
    print(f"=== {CLASS_NAME} — Helpdesk Bot (Last-6-Messages Memory + Fee Calculator Tool) ===")
    print("Type your question below, or type 'exit' to quit.\n")
    bot = MemoryHelpdeskBot(memory_type="last_6_messages", use_fee_tool=True)

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye! (0.0 s)")
            break

        if user_input.strip().lower() == "exit":
            print("Bot: Thank you for contacting us. Goodbye! (0.0 s)")
            break

        res = bot.ask(user_input)
        tool_tag = " [tool: calculate_fee]" if res["tool_called"] == "Y" else ""
        print(f"Bot: {' '.join(res['answer'].splitlines())} ({res['elapsed_sec']:.1f} s){tool_tag}")


def main():
    parser = argparse.ArgumentParser(description=f"{CLASS_NAME} — Session 4 Helpdesk Bot")
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run Task 3 asserts, Task 1 memory_chat, Task 2 memory_comparison, and Task 4 tool_chat_log",
    )
    args = parser.parse_args()

    if args.run_all:
        run_fee_tool_asserts()
        run_task1_memory_chat()
        run_task2_memory_comparison()
        run_task4_tool_chat()
    else:
        run_interactive_cli()


if __name__ == "__main__":
    main()
