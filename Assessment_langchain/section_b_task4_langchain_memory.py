"""
Assessment M16-A1 | Section B - Task 4
LangChain Food Order Assistant with ConversationBufferMemory & ConversationChain.

Usage:
  1. Run the required 5-turn simulation + exit memory dump (default):
       python section_b_task4_langchain_memory.py

  2. Interactive CLI loop (type 'exit' to stop, print total turns, and dump full memory buffer):
       python section_b_task4_langchain_memory.py --interactive
"""

import argparse
import os
import time
from langchain_core.prompts import PromptTemplate

# Support both LangChain 0.3 (langchain.chains / langchain.memory) and LangChain 1.x (langchain_classic)
try:
    from langchain.chains import ConversationChain
    from langchain.memory import ConversationBufferMemory
except ImportError:
    from langchain_classic.chains import ConversationChain
    from langchain_classic.memory import ConversationBufferMemory


def build_llm():
    """Return a LangChain chat model using GEMINI_API_KEY, OPENAI_API_KEY, or local Ollama."""
    gemini_key = os.environ.get("GEMINI_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=gemini_key,
            temperature=0,
        )
    if openai_key:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=openai_key,
            temperature=0,
        )
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=os.environ.get("OLLAMA_MODEL", "llama3.2"),
        temperature=0,
    )


def create_quickbite_chain() -> tuple[ConversationChain, ConversationBufferMemory]:
    """
    Initialise ConversationBufferMemory and attach it to a ConversationChain with
    a custom QuickBite Food Delivery system prompt. Explicitly verifies memory_key alignment.
    """
    memory_key = "history"
    memory = ConversationBufferMemory(
        memory_key=memory_key,
        human_prefix="User",
        ai_prefix="QuickBite",
        return_messages=False,
    )

    template = (
        "System: You are a friendly, helpful order assistant for QuickBite Food Delivery.\n"
        "IMPORTANT RULES:\n"
        "1. Once the user states their delivery address or dietary preference, remember them accurately "
        "throughout the entire session and reference them naturally in later turns without making the user repeat them.\n"
        "2. Keep every reply concise, warm, and tailored to the user's stored preferences.\n\n"
        "Conversation History:\n"
        "{history}\n"
        "User: {input}\n"
        "QuickBite:"
    )

    prompt = PromptTemplate(input_variables=[memory_key, "input"], template=template)

    # Verify memory_key matches the prompt template variable
    assert memory.memory_key in prompt.input_variables, (
        f"memory_key '{memory.memory_key}' not found in prompt variables {prompt.input_variables}"
    )

    llm = build_llm()
    chain = ConversationChain(
        llm=llm,
        memory=memory,
        prompt=prompt,
        verbose=False,
    )
    return chain, memory


def print_exit_summary(turn_count: int, memory: ConversationBufferMemory) -> None:
    print("\n" + "=" * 70)
    print(f"SESSION ENDED | Total Conversation Turns: {turn_count}")
    print("=" * 70)
    print("--- FULL MEMORY BUFFER DUMP ---")
    print(memory.buffer)
    print("=" * 70)


def run_simulated_5_turns() -> None:
    print("=" * 70)
    print("SECTION B - TASK 4: QUICKBITE LANGCHAIN ASSISTANT (5-TURN SIMULATION)")
    print("=" * 70)

    chain, memory = create_quickbite_chain()

    scripted_turns = [
        # Turn 1: User states delivery address
        "Hi QuickBite! My delivery address is 402 Gulmohar Residency, Navrangpura, Ahmedabad.",
        # Turn 2: User states dietary preference
        "Please note that I am strictly vegetarian and avoid mushrooms.",
        # Turn 3: User asks for a recommendation
        "Can you recommend two tasty dinner options for me tonight?",
        # Turn 4: Follow-up answerable only using earlier address & dietary context
        "Great, confirm which dietary rule you followed and where my order will be delivered.",
        # Turn 5: Unrelated question to test that earlier context stays retained
        "By the way, what payment methods do food delivery apps usually accept? And remind me of my saved address at the end.",
        # Exit command
        "exit",
    ]

    turns_completed = 0
    for user_msg in scripted_turns:
        if user_msg.strip().lower() == "exit":
            print("User: exit")
            print_exit_summary(turns_completed, memory)
            break

        print(f"\nUser: {user_msg}")
        reply = chain.predict(input=user_msg).strip()
        print(f"QuickBite: {reply}")
        turns_completed += 1
        time.sleep(2.0)


def run_interactive_loop() -> None:
    print("=" * 70)
    print("SECTION B - TASK 4: QUICKBITE LANGCHAIN ASSISTANT (INTERACTIVE MODE)")
    print("Type 'exit' to finish and dump the full memory buffer.")
    print("=" * 70)

    chain, memory = create_quickbite_chain()
    turns_completed = 0

    while True:
        try:
            user_msg = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print_exit_summary(turns_completed, memory)
            break

        if user_msg.lower() == "exit":
            print_exit_summary(turns_completed, memory)
            break

        if not user_msg:
            print("QuickBite: Please type a message or 'exit' to quit.")
            continue

        reply = chain.predict(input=user_msg).strip()
        print(f"QuickBite: {reply}")
        turns_completed += 1


def main():
    parser = argparse.ArgumentParser(description="QuickBite LangChain Assistant with Memory")
    parser.add_argument("--interactive", action="store_true", help="Run interactive terminal loop instead of 5-turn simulation")
    args = parser.parse_args()

    if args.interactive:
        run_interactive_loop()
    else:
        run_simulated_5_turns()


if __name__ == "__main__":
    main()
