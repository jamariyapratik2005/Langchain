"""
Assessment M16-A1 | Section B - Task 3
Streamlit App: LLM-Powered Dish Description Generator
Works with Gemini OpenAI-compatible API (GEMINI_API_KEY), OpenAI (OPENAI_API_KEY),
or local Ollama OpenAI-compatible endpoint (http://localhost:11434/v1).

Run:
  set GEMINI_API_KEY=your_key
  streamlit run section_b_task3_dish_description_app.py
"""

import os
import streamlit as st
from openai import OpenAI

st.set_page_config(
    page_title="QuickBite — Dish Description Generator",
    page_icon="🍽️",
    layout="centered",
)

LENGTH_GUIDELINES = {
    "Short": "1 to 2 crisp sentences (around 20-35 words)",
    "Medium": "3 to 4 appetizing sentences (around 50-75 words)",
    "Long": "a rich menu paragraph of 5 to 6 sentences (around 90-120 words)",
}


def get_llm_client_and_model() -> tuple[OpenAI, str]:
    """
    Create an OpenAI-compatible client from environment variables:
      1. GEMINI_API_KEY -> Gemini OpenAI-compatible endpoint
      2. OPENAI_API_KEY -> OpenAI or custom OPENAI_BASE_URL
      3. Fallback -> Local Ollama OpenAI-compatible server (http://localhost:11434/v1)
    """
    gemini_key = os.environ.get("GEMINI_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if gemini_key:
        client = OpenAI(
            api_key=gemini_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        return client, model

    if openai_key:
        base_url = os.environ.get("OPENAI_BASE_URL")
        client = OpenAI(api_key=openai_key, base_url=base_url) if base_url else OpenAI(api_key=openai_key)
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        return client, model

    # Local Ollama OpenAI-compatible endpoint
    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    client = OpenAI(api_key="ollama", base_url=ollama_url)
    model = os.environ.get("OLLAMA_MODEL", "llama3.2")
    return client, model


def build_dish_prompt(dish_name: str, cuisine_type: str, length_choice: str) -> str:
    """Build a structured prompt for generating an appetising customer-facing dish description."""
    length_guide = LENGTH_GUIDELINES[length_choice]
    return (
        "You are a creative culinary copywriter for QuickBite Food Delivery.\n"
        f"Dish Name: {dish_name.strip()}\n"
        f"Cuisine Type: {cuisine_type.strip()}\n"
        f"Preferred Length: {length_choice} — {length_guide}\n\n"
        "Instructions:\n"
        "- Write in a mouth-watering, appetising, customer-facing tone suitable for a food delivery menu.\n"
        "- Highlight authentic flavours, aromas, and textures matching the cuisine.\n"
        "- Return ONLY the promotional description text with no quotation marks or extra commentary."
    )


def generate_description(dish_name: str, cuisine_type: str, length_choice: str) -> str:
    """Print the final prompt to terminal for debugging, call the LLM, and return the description."""
    final_prompt = build_dish_prompt(dish_name, cuisine_type, length_choice)

    # Print final prompt to terminal for debugging
    print("\n" + "=" * 60)
    print("[DEBUG] Final Dish Description Prompt Sent to LLM:")
    print(final_prompt)
    print("=" * 60 + "\n")

    client, model_name = get_llm_client_and_model()
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You write appetising food delivery menu descriptions."},
            {"role": "user", "content": final_prompt},
        ],
        temperature=0.7,
    )
    return (response.choices[0].message.content or "").strip()


# Session state storage so Regenerate works without re-entering inputs
if "generated_desc" not in st.session_state:
    st.session_state.generated_desc = ""
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = None

st.title("🍽️ QuickBite Dish Description Generator")
st.caption("Generate appetising promotional menu descriptions using a structured LLM prompt.")

dish_name = st.text_input("Dish Name", value="Paneer Tikka Masala", placeholder="e.g. Paneer Tikka Masala")
cuisine_type = st.text_input("Cuisine Type", value="North Indian", placeholder="e.g. North Indian")
description_length = st.selectbox("Description Length", options=["Short", "Medium", "Long"], index=1)

col1, col2 = st.columns(2)
with col1:
    generate_clicked = st.button("Generate Description", type="primary", use_container_width=True)
with col2:
    regenerate_clicked = st.button("Regenerate", use_container_width=True)

if generate_clicked or regenerate_clicked:
    active_dish = dish_name.strip()
    active_cuisine = cuisine_type.strip()
    active_length = description_length

    if regenerate_clicked and st.session_state.last_inputs and not active_dish:
        active_dish, active_cuisine, active_length = st.session_state.last_inputs

    if not active_dish or not active_cuisine:
        st.error("Please enter both Dish Name and Cuisine Type.")
    else:
        st.session_state.last_inputs = (active_dish, active_cuisine, active_length)
        with st.spinner("Generating description..."):
            try:
                st.session_state.generated_desc = generate_description(
                    active_dish, active_cuisine, active_length
                )
            except Exception as exc:
                st.error(f"Failed to generate description: {exc}")

if st.session_state.generated_desc:
    st.subheader("Generated Promotional Description")
    with st.container(border=True):
        st.markdown(f"**{dish_name.strip()}** *({cuisine_type.strip()} — {description_length})*")
        st.write(st.session_state.generated_desc)

    char_count = len(st.session_state.generated_desc)
    st.caption(f"Character count: **{char_count}** characters")
