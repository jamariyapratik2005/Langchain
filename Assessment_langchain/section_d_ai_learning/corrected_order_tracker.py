"""
Assessment M16-A1 | Section D - Deliverable 2B: Corrected & Debugged Version
Every changed line is clearly commented explaining what was wrong in the AI's original code.
"""

import os
import re
from langchain_core.prompts import PromptTemplate

# FIX 1: Replaced non-existent `ConversationalChain` with `ConversationChain`
#        (with langchain_classic fallback for LangChain v1.x compatibility).
try:
    from langchain.chains import ConversationChain
    from langchain.memory import ConversationBufferMemory
except ImportError:
    from langchain_classic.chains import ConversationChain
    from langchain_classic.memory import ConversationBufferMemory

ORDER_STATUS = {
    "#101": "Preparing",
    "#102": "Out for delivery",
    "#103": "Delivered",
    "#104": "Confirmed - Waiting for rider",
}


def build_llm():
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=api_key,
            temperature=0,
        )
    from langchain_ollama import ChatOllama
    return ChatOllama(model=os.environ.get("OLLAMA_MODEL", "llama3.2"), temperature=0)


def extract_order_ids(text: str) -> list[str]:
    """FIX 3A: Safely extract order IDs like '#101' or '#102' via regex instead of crashing on IndexError."""
    return re.findall(r"#\d+", text)


def main():
    llm = build_llm()

    # FIX 2A: Aligned memory_key="history" with {history} inside PromptTemplate so memory works without ValueError.
    memory = ConversationBufferMemory(memory_key="history")
    prompt = PromptTemplate(
        input_variables=["history", "input"],  # FIX 2B: Included 'history' in input_variables
        template=(
            "You are QuickBite's helpful food delivery order-tracking assistant.\n"
            "Use the conversation history so follow-up questions like 'What about order #102?' "
            "are answered naturally in context without asking the user to clarify.\n\n"
            "Conversation History:\n{history}\n"  # FIX 2C: Added {history} placeholder into template
            "User: {input}\n"
            "Assistant:"
        ),
    )

    # FIX 1B: Instantiated the real `ConversationChain` class.
    chain = ConversationChain(llm=llm, memory=memory, prompt=prompt, verbose=False)

    # FIX 4A: Track unique order IDs in a set from the start.
    unique_queried_ids: set[str] = set()

    print("=== QuickBite Order-Tracking Assistant (type 'quit' to exit) ===")
    while True:
        raw_input = input("\nYou: ")
        # FIX 4B: Strip leading/trailing whitespace and lowercase before checking 'quit' or empty input.
        user_input = raw_input.strip()
        if user_input.lower() == "quit":
            print(f"\nSession Summary: {len(unique_queried_ids)} unique order ID(s) queried: {sorted(unique_queried_ids)}")
            print("Goodbye!")
            break
        if not user_input:
            print("Assistant: Please enter an order question (e.g., 'Status of #101') or type 'quit'.")
            continue

        # FIX 3B: Safely look up all mentioned order IDs using `.get()` to handle missing/unknown IDs cleanly.
        found_ids = extract_order_ids(user_input)
        lookup_notes = []
        for oid in found_ids:
            unique_queried_ids.add(oid)
            status = ORDER_STATUS.get(oid)
            if status is not None:
                lookup_notes.append(f"Order {oid} -> {status}")
            else:
                lookup_notes.append(f"Order {oid} -> NOT FOUND in system")

        if lookup_notes:
            enriched_input = f"{user_input} [System Lookup: {'; '.join(lookup_notes)}]"
        else:
            enriched_input = user_input

        reply = chain.predict(input=enriched_input).strip()
        print(f"Assistant: {reply}")


if __name__ == "__main__":
    main()
