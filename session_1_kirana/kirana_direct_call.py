"""
Session 1 (LangChain GenAI Projects) | Task 1
Direct Gemini API call (temperature=0) using hand-built f-string prompts for 5 fictional kirana products.
Saves every prompt and reply to direct_outputs.txt.
"""

import os
import time
from google import genai
from google.genai import types

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(BASE_DIR, "direct_outputs.txt")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# 5 invented fictional kirana products (name, price_inr, pack_size)
PRODUCTS = [
    {"name": "Surya Gold Chakki Atta", "price_inr": 295, "pack_size": "5 kg"},
    {"name": "Narmada Pure Gir Ghee", "price_inr": 760, "pack_size": "1 litre"},
    {"name": "Kutch Kesar Elaichi Chai", "price_inr": 185, "pack_size": "250 g"},
    {"name": "Sabarmati Unpolished Toor Dal", "price_inr": 172, "pack_size": "1 kg"},
    {"name": "Amdavad Cold-Pressed Groundnut Oil", "price_inr": 1080, "pack_size": "5 litres"},
]


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def main():
    client = get_client()
    output_blocks = []

    print("=== Task 1: Direct Gemini API Calls (f-string prompts, temperature=0) ===\n")

    for idx, prod in enumerate(PRODUCTS, start=1):
        # Hand-built f-string prompt
        prompt = (
            f"Write a crisp 20-word shelf description for a kirana store product.\n"
            f"Product Name: {prod['name']}\n"
            f"Price: Rs {prod['price_inr']}\n"
            f"Pack Size: {prod['pack_size']}\n"
            f"Keep the shelf description strictly 20 words or fewer. Output ONLY the description."
        )

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        reply = (response.text or "").strip()
        word_count = len(reply.split())

        block = (
            f"==================== Product {idx}: {prod['name']} ====================\n"
            f"PROMPT:\n{prompt}\n\n"
            f"REPLY ({word_count} words):\n{reply}\n"
        )
        output_blocks.append(block)
        print(f"[{idx}/5] {prod['name']} ({word_count} words) -> {reply}")

        if idx < len(PRODUCTS):
            time.sleep(2.0)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(output_blocks))

    print(f"\nSaved all 5 prompts and replies to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
