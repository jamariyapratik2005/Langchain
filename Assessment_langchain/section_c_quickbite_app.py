"""
Assessment M16-A1 | Section C - Mini Capstone Project
QuickBite AI Intelligent Food Delivery Assistant (Streamlit + Flask ML API + LangChain Agent + Memory + Menu Search)

Prerequisites:
  1. Run Task B1 once to create delivery_model.joblib:
       python section_b_task1_save_load_model.py
  2. Start Task B2 Flask API in a separate terminal:
       python section_b_task2_flask_api.py
  3. Set GEMINI_API_KEY (or OPENAI_API_KEY) and launch this Streamlit app:
       set GEMINI_API_KEY=your_key
       streamlit run section_c_quickbite_app.py
"""

import html
import json
import os
import urllib.error
import urllib.request
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MENU_JSON_PATH = os.path.join(BASE_DIR, "menu_items.json")
FLASK_PREDICT_URL = os.environ.get("QUICKBITE_PREDICT_URL", "http://127.0.0.1:5000/predict")

st.set_page_config(
    page_title="QuickBite AI — Intelligent Food Delivery Assistant",
    page_icon="🍔",
    layout="wide",
)


# ==============================================================================
# 1. MENU SEARCH FEATURE (Loads menu_items.json, filters by dietary pref & cuisine, top 3)
# ==============================================================================
@st.cache_data
def load_menu(path: str = MENU_JSON_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def search_menu_items(user_message: str, dietary_pref: str, menu: list[dict], top_n: int = 3) -> list[dict]:
    """
    Filter menu items by dietary preference ('Vegetarian', 'Non-Vegetarian Only', 'Any / No Restriction')
    and any cuisine or dish keyword mentioned in `user_message`. Returns up to top_n items.
    """
    pref_low = dietary_pref.strip().lower()
    if pref_low in {"vegetarian", "veg", "vegan"}:
        filtered = [item for item in menu if item.get("veg") is True]
    elif pref_low in {"non-vegetarian only", "non-veg"}:
        filtered = [item for item in menu if item.get("veg") is False]
    else:
        filtered = list(menu)

    msg_low = user_message.lower()
    cuisines_present = {item["cuisine"].lower() for item in menu}
    mentioned_cuisines = [c for c in cuisines_present if c in msg_low]

    if mentioned_cuisines:
        cuisine_matches = [item for item in filtered if item["cuisine"].lower() in mentioned_cuisines]
        if cuisine_matches:
            return cuisine_matches[:top_n]

    # Keyword overlap scoring on dish name / cuisine
    msg_tokens = {tok for tok in msg_low.replace(",", " ").replace("?", " ").split() if len(tok) >= 3}
    scored = []
    for item in filtered:
        item_text = f"{item['name']} {item['cuisine']}".lower()
        score = sum(1 for tok in msg_tokens if tok in item_text)
        scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [pair[1] for pair in scored[:top_n]]


# ==============================================================================
# 2. CUSTOM LANGCHAIN TOOL: get_delivery_estimate -> calls local Flask /predict API
# ==============================================================================
@tool
def get_delivery_estimate(distance_km: float, num_items: int, rain_flag: int = 0) -> str:
    """
    Call QuickBite's local Flask ML /predict API to estimate delivery time in minutes.
    Args:
      distance_km: Distance from restaurant to customer in kilometres (float, e.g. 4.5).
      num_items: Number of food items in the order (int, e.g. 3).
      rain_flag: Weather flag — 1 if it is raining, 0 if clear/dry weather.
    """
    payload = json.dumps({
        "distance_km": float(distance_km),
        "num_items": int(num_items),
        "rain_flag": 1 if int(rain_flag) else 0,
    }).encode("utf-8")

    req = urllib.request.Request(
        FLASK_PREDICT_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        eta = data.get("predicted_delivery_time_min")
        weather_desc = "rainy weather" if int(rain_flag) else "clear weather"
        return (
            f"Estimated delivery time is {eta} minutes for {int(num_items)} item(s) "
            f"over {float(distance_km):.1f} km in {weather_desc}."
        )
    except urllib.error.URLError as exc:
        return (
            f"Could not reach QuickBite Flask prediction API at {FLASK_PREDICT_URL} ({exc.reason}). "
            "Please start section_b_task2_flask_api.py first."
        )
    except Exception as exc:
        return f"Delivery estimate error: {exc}"


# ==============================================================================
# 3. LLM & FEW-SHOT SYSTEM PROMPT + AGENT TURN EXECUTOR
# ==============================================================================
def get_bound_llm():
    gemini_key = os.environ.get("GEMINI_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=gemini_key,
            temperature=0,
        )
    elif openai_key:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=openai_key,
            temperature=0,
        )
    else:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(
            model=os.environ.get("OLLAMA_MODEL", "llama3.2"),
            temperature=0,
        )
    return llm.bind_tools([get_delivery_estimate])


def build_system_prompt(address: str, dietary_pref: str, top_menu_items: list[dict]) -> str:
    """
    Construct system prompt with persistent sidebar profile, top-3 filtered menu items,
    and 2 complete few-shot example exchanges demonstrating QuickBite's tone and brevity.
    """
    menu_lines = "\n".join(
        f"- {item['name']} ({item['cuisine']} | {'Veg' if item['veg'] else 'Non-Veg'} | Rs {item['price']})"
        for item in top_menu_items
    )

    return f"""You are QuickBite AI, the intelligent food delivery assistant for QuickBite.

Saved Customer Session Profile:
- Delivery Address: {address or 'Not provided yet'}
- Dietary Preference: {dietary_pref}

Top 3 Matching Menu Items for This Turn:
{menu_lines or '- No matching menu items found'}

Rules:
- Always respect the customer's saved Dietary Preference and Delivery Address automatically.
- Whenever the customer asks how long their order will take or asks for a delivery time estimate, you MUST invoke the `get_delivery_estimate` tool (if distance/items/rain are omitted, default to distance_km=4.0, num_items=2, rain_flag=0 unless stated).
- Keep replies friendly, concise (2-4 lines), and show prices in Rs.

Few-Shot Style Examples:
Example 1:
User: Recommend something Italian for dinner tonight.
QuickBite: Based on your Vegetarian preference, I recommend **Margherita Wood-Fired Pizza** (Rs 290) or **Penne Arrabbiata Pasta** (Rs 260). Both can be delivered straight to your saved address!

Example 2:
User: How long will 3 items take to deliver from 5 km away if it is raining?
QuickBite: [Calls get_delivery_estimate(distance_km=5.0, num_items=3, rain_flag=1)]
Your order of 3 items over 5.0 km in rainy weather will take approximately 42.9 minutes to reach your saved address.
"""


def run_agent_turn(user_text: str, address: str, dietary_pref: str, menu: list[dict]) -> tuple[str, list[dict], list[dict]]:
    """Run one LangChain agent turn with session memory, menu search injection, and tool calling."""
    top3_menu = search_menu_items(user_text, dietary_pref, menu, top_n=3)
    sys_prompt = build_system_prompt(address, dietary_pref, top3_menu)

    llm_with_tools = get_bound_llm()

    # Build message list from LangChain memory buffer stored in st.session_state.lc_memory
    messages = [
        SystemMessage(content=sys_prompt),
        *st.session_state.lc_memory,
        HumanMessage(content=user_text),
    ]

    tool_trace = []
    response = llm_with_tools.invoke(messages)

    if getattr(response, "tool_calls", None):
        messages.append(response)
        for tc in response.tool_calls:
            t_name = tc.get("name", "")
            t_args = tc.get("args", {}) or {}
            tc_id = tc.get("id", "call_1")
            if t_name == "get_delivery_estimate":
                t_out = get_delivery_estimate.invoke(t_args)
            else:
                t_out = f"Unknown tool: {t_name}"
            tool_trace.append({"tool": t_name, "args": t_args, "output": t_out})
            messages.append(ToolMessage(content=str(t_out), tool_call_id=tc_id))

        final_resp = llm_with_tools.invoke(messages)
        content = final_resp.content
    else:
        content = response.content

    if isinstance(content, list):
        answer = " ".join(p.get("text", str(p)) if isinstance(p, dict) else str(p) for p in content).strip()
    else:
        answer = str(content).strip()

    # Update LangChain conversation memory
    st.session_state.lc_memory.append(HumanMessage(content=user_text))
    st.session_state.lc_memory.append(AIMessage(content=answer))

    return answer, tool_trace, top3_menu


# ==============================================================================
# 4. STREAMLIT UI: SIDEBAR + RIGHT/LEFT CHAT BUBBLES + CLEAR CHAT BUTTON
# ==============================================================================
if "lc_memory" not in st.session_state:
    st.session_state.lc_memory = []
if "display_messages" not in st.session_state:
    st.session_state.display_messages = []
if "delivery_address" not in st.session_state:
    st.session_state.delivery_address = "402 Gulmohar Residency, Navrangpura, Ahmedabad"
if "dietary_pref" not in st.session_state:
    st.session_state.dietary_pref = "Vegetarian"

menu_catalog = load_menu()

# Custom CSS for Right-aligned User Bubbles & Left-aligned Assistant Bubbles
st.markdown(
    """
    <style>
    .chat-row-user {
        display: flex;
        justify-content: flex-end;
        margin: 8px 0;
    }
    .chat-bubble-user {
        background-color: #1565C0;
        color: #FFFFFF;
        padding: 10px 15px;
        border-radius: 16px 16px 2px 16px;
        max-width: 72%;
        font-size: 0.96rem;
        line-height: 1.45;
    }
    .chat-row-bot {
        display: flex;
        justify-content: flex-start;
        margin: 8px 0;
    }
    .chat-bubble-bot {
        background-color: #F1F3F6;
        color: #1F2937;
        padding: 10px 15px;
        border-radius: 16px 16px 16px 2px;
        max-width: 76%;
        border: 1px solid #DCE1E8;
        font-size: 0.96rem;
        line-height: 1.45;
    }
    .bubble-label {
        font-size: 0.75rem;
        font-weight: 700;
        opacity: 0.8;
        margin-bottom: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar: Persistent Delivery Address, Dietary Preference & Clear Chat
with st.sidebar:
    st.header("📍 Customer Profile")
    st.session_state.delivery_address = st.text_area(
        "Delivery Address",
        value=st.session_state.delivery_address,
        height=80,
    )
    st.session_state.dietary_pref = st.selectbox(
        "Dietary Preference",
        options=["Vegetarian", "Any / No Restriction", "Non-Vegetarian Only"],
        index=["Vegetarian", "Any / No Restriction", "Non-Vegetarian Only"].index(st.session_state.dietary_pref),
    )

    st.divider()
    st.write(f"**Menu Items Loaded:** {len(menu_catalog)}")
    st.write(f"**Memory Messages:** {len(st.session_state.lc_memory)}")
    st.caption(f"ETA Tool Endpoint: `{FLASK_PREDICT_URL}`")

    st.divider()
    if st.button("Clear Chat", type="secondary", use_container_width=True):
        st.session_state.lc_memory = []
        st.session_state.display_messages = []
        st.rerun()

st.title("🍔 QuickBite AI — Intelligent Food Delivery Assistant")
st.caption("Combines Flask ML delivery-time prediction (`get_delivery_estimate`), menu search, few-shot prompting, and LangChain memory.")

# Render chat history in right-aligned (user) / left-aligned (assistant) bubbles
for item in st.session_state.display_messages:
    safe_text = html.escape(item["content"]).replace("\n", "<br/>")
    if item["role"] == "user":
        st.markdown(
            f'<div class="chat-row-user"><div class="chat-bubble-user">'
            f'<div class="bubble-label">You</div>{safe_text}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="chat-row-bot"><div class="chat-bubble-bot">'
            f'<div class="bubble-label">QuickBite AI</div>{safe_text}</div></div>',
            unsafe_allow_html=True,
        )
        if item.get("tool_trace") or item.get("menu_matches"):
            with st.expander("🔍 Context & Tool Details"):
                if item.get("menu_matches"):
                    st.write("**Top-3 Menu Context Injected:**", [m["name"] for m in item["menu_matches"]])
                if item.get("tool_trace"):
                    st.write("**Tool Calls Executed:**")
                    st.json(item["tool_trace"])

# Chat Input
prompt_input = st.chat_input("Ask for cuisine recommendations or how long your order will take...")

if prompt_input:
    cleaned = prompt_input.strip()
    if cleaned:
        st.session_state.display_messages.append({"role": "user", "content": cleaned})
        with st.spinner("QuickBite AI is checking the menu and delivery estimate..."):
            try:
                reply_text, tool_calls_used, top3_injected = run_agent_turn(
                    cleaned,
                    address=st.session_state.delivery_address,
                    dietary_pref=st.session_state.dietary_pref,
                    menu=menu_catalog,
                )
            except Exception as exc:
                reply_text = f"Sorry, I ran into an error: {exc}"
                tool_calls_used = []
                top3_injected = []

        st.session_state.display_messages.append({
            "role": "assistant",
            "content": reply_text,
            "tool_trace": tool_calls_used,
            "menu_matches": top3_injected,
        })
        st.rerun()
