"""
Assessment M16-A1 | Section D - Deliverable 2A: AI's Original Code (Before Debugging)
Contains deliberate bugs commonly produced by AI coding assistants:
  - Bug 1: Wrong class name `ConversationalChain` (ImportError in LangChain)
  - Bug 2: Mismatched memory_key="chat_history" vs missing `{history}` in PromptTemplate (ValueError + no memory context)
  - Bug 3: Direct dictionary indexing `ORDER_STATUS[order_id]` crashes with KeyError when an order ID is not found
  - Bug 4: Exact string check `user_input == "quit"` fails on whitespace/capitalization and misses regex ID extraction
"""

import os
from langchain.chains import ConversationalChain  # BUG 1: Wrong class name (should be ConversationChain)
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

ORDER_STATUS = {
    "#101": "Preparing",
    "#102": "Out for delivery",
    "#103": "Delivered",
    "#104": "Confirmed - Waiting for rider",
}

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.environ.get("GEMINI_API_KEY"), temperature=0)

# BUG 2: memory_key is "chat_history", but prompt template omits {chat_history} / {history} completely
memory = ConversationBufferMemory(memory_key="chat_history")
prompt = PromptTemplate(
    input_variables=["input"],
    template="You are a food delivery order tracker.\nUser: {input}\nAssistant:",
)

chain = ConversationalChain(llm=llm, memory=memory, prompt=prompt)
queried_ids = []

while True:
    user_input = input("You: ")
    # BUG 4: Does not strip whitespace or lowercase before checking 'quit'
    if user_input == "quit":
        print(f"Total unique order IDs queried: {len(set(queried_ids))}")
        break

    # BUG 3: Naive word lookup + direct dict access causes KeyError if unknown order ID like #999 is typed
    words = user_input.split()
    order_id = [w for w in words if w.startswith("#")][0]  # Crashes with IndexError if no '#' in message
    status = ORDER_STATUS[order_id]  # Crashes with KeyError if ID not in dictionary
    queried_ids.append(order_id)

    reply = chain.predict(input=f"{user_input} (Order {order_id} status is: {status})")
    print(f"Assistant: {reply}")
