"""
LESSON 07: Memory — Conversations That Actually Remember
=========================================================
Concepts covered:
  - Why LLMs have no memory by default
  - The modern approach: just keep a list of messages
  - Building a simple chatbot with manual history management
  - MemorySaver with agents — persistent state across turns
  - Multi-user memory with thread_id (session isolation)
  - Trimming conversation history to avoid context limit issues
  - The deprecated memory classes (so you recognize them in old code)

Run this file:
  python lessons/07_memory.py
"""

from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    trim_messages,
)
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

model = ChatOpenAI(model="gpt-5-nano", temperature=0)

print("=" * 60)
print("LESSON 07: Memory and Conversation History")
print("=" * 60)

# ── 1. The memoryless problem ─────────────────────────────────────────────────
print("\n--- Part 1: LLMs have no memory by default ---")

# Without memory management, every call is independent
response1 = model.invoke([HumanMessage(content="My name is Alex.")])
print(f"Turn 1 — we said 'My name is Alex.'")
print(f"AI: {response1.content}")

response2 = model.invoke([HumanMessage(content="What is my name?")])
print(f"\nTurn 2 — we asked 'What is my name?' (NEW call, no history)")
print(f"AI: {response2.content}")
print("↑ The AI has no idea. Each invoke() is completely independent.")


# ── 2. The modern solution: keep a list ───────────────────────────────────────
#
# Simple, explicit, works with every component.
# Maintain a list of messages and pass the FULL history every time.
#
print("\n--- Part 2: Manual history management ---")

system_prompt = SystemMessage(
    content="You are a helpful assistant. Be friendly and concise."
)


def simple_chatbot():
    """A minimal chatbot with memory."""
    history = []

    def chat(user_input: str) -> str:
        history.append(HumanMessage(content=user_input))

        # Pass system prompt + full history every time
        response = model.invoke([system_prompt] + history)

        history.append(response)  # store the AIMessage
        return response.content

    return chat


bot = simple_chatbot()

# Simulate a conversation
turns = [
    "My name is Jordan and I'm learning Python.",
    "I'm building a web scraper project.",
    "What's my name and what am I working on?",  # tests memory
]

for turn in turns:
    print(f"\nUser: {turn}")
    response = bot(turn)
    print(f"Bot:  {response}")


# ── 3. History trimming — avoiding context limit errors ───────────────────────
#
# Conversation history grows forever. Eventually it exceeds the model's context window.
# Solution: trim old messages while keeping the conversation coherent.
#
print("\n--- Part 3: Trimming conversation history ---")
long_history = []
for i in range(20):
    long_history.append(
        HumanMessage(content=f"Message {i}: Tell me something interesting.")
    )
    long_history.append(
        AIMessage(
            content=f"Response {i}: Here's something interesting about topic {i}..."
        )
    )

print(f"History length before trimming: {len(long_history)} messages")
# trim_messages keeps the most recent messages up to a token limit
trimmed = trim_messages(
    long_history,
    max_tokens=500,  # keep at most 500 tokens of history
    strategy="last",  # keep the LAST N tokens (most recent context)
    token_counter=model,  # use the model to count tokens accurately
    include_system=True,  # always keep system messages if present
    allow_partial=False,  # don't cut messages in half
    start_on="human",  # always start with a human message (required)
)

print(f"History length after trimming:  {len(trimmed)} messages")
print(f"Trimmed history covers the {len(trimmed)} most recent messages.")

# ── 4. Agent with persistent memory ──────────────────────────────────────────
#
# MemorySaver stores the full conversation state per thread_id.
# This is the recommended approach for agents in LangChain 0.2+
#
print("\n--- Part 4: Agent with MemorySaver ---")


@tool
def get_user_account(account_id: str) -> str:
    """Look up user account details. Use when asked about account information,
    subscription status, or user profile details."""
    accounts = {
        "U001": "Jordan Kim | Pro Plan | Active since 2023-03 | 3 projects",
        "U002": "Sarah Chen | Free Plan | Active since 2024-01 | 1 project",
    }
    return accounts.get(account_id, f"Account {account_id} not found")


@tool
def list_user_projects(account_id: str) -> str:
    """List all projects for a user account. Use when asked about what projects
    a user has or what they're working on."""
    projects = {
        "U001": "1. Python scraper (active), 2. React dashboard (paused), 3. ML classifier (complete)",
        "U002": "1. Portfolio website (active)",
    }
    return projects.get(account_id, f"No projects found for account {account_id}")


# MemorySaver stores state in memory (use SqliteSaver or PostgresSaver for production)
memory = MemorySaver()

agent_with_memory = create_agent(
    model=model,
    tools=[get_user_account, get_user_projects := list_user_projects],
    state_modifier=(
        "You are a helpful customer support assistant. "
        "Remember information the user shares across the conversation."
    ),
    checkpointer=memory,  # ← this enables persistent memory
)

# ── 5. Multi-user isolation with thread_id ───────────────────────────────────
#
# Each thread_id gets its own isolated memory.
# Use user IDs, session IDs, or conversation IDs as thread_id values.
#
print("\n--- Part 5: Multi-user isolation ---")

# Simulate two different users having separate conversations
user_a_config = {"configurable": {"thread_id": "user_session_jordan"}}
user_b_config = {"configurable": {"thread_id": "user_session_sarah"}}


def agent_chat(message: str, config: dict) -> str:
    """Helper to invoke the memory agent and get the last message."""
    result = agent_with_memory.invoke(
        {"messages": [HumanMessage(content=message)]},
        config=config,
    )
    return result["messages"][-1].content


# User A: Jordan's conversation
print("USER A (Jordan) — Thread: user_session_jordan")
print("-" * 50)

r1 = agent_chat("Hi! My account ID is U001.", user_a_config)
print(f"A Turn 1: {r1[:100]}...")

r2 = agent_chat("What projects do I have?", user_a_config)
print(f"A Turn 2: {r2[:150]}...")

r3 = agent_chat(
    "Which of my projects is complete?", user_a_config
)  # requires memory of U001
print(f"A Turn 3: {r3[:150]}...")


# User B: Sarah's separate conversation (completely isolated from Jordan's)
print("\nUSER B (Sarah) — Thread: user_session_sarah")
print("-" * 50)

r4 = agent_chat("Hello! I'm account U002.", user_b_config)
print(f"B Turn 1: {r4[:100]}...")

r5 = agent_chat(
    "What's my plan?", user_b_config
)  # agent remembers U002 within THIS session
print(f"B Turn 2: {r5[:150]}...")

# Verify isolation: Jordan's thread still knows about Jordan
r6 = agent_chat("Remind me — what plan am I on?", user_a_config)
print(f"\nA Turn 4 (back to Jordan): {r6[:150]}...")


# ── 6. Understanding what MemorySaver stores ──────────────────────────────────
print("\n--- Part 6: What's in memory ---")

# You can inspect the checkpoint state for any thread
state = agent_with_memory.get_state(user_a_config)
messages_in_memory = state.values.get("messages", [])
print(f"Jordan's thread has {len(messages_in_memory)} messages stored")
print(f"Message types: {[type(m).__name__ for m in messages_in_memory]}")


# ── 7. The old deprecated memory classes ─────────────────────────────────────
#
# You'll see these in older tutorials and code — they're in langchain-classic now.
# Understanding them helps you migrate old code.
#
print("\n--- Part 7: Legacy memory classes (for context only) ---")
print("""
  OLD (deprecated — you'll see in older tutorials):
  
    from langchain.memory import ConversationBufferMemory
    memory = ConversationBufferMemory()
    # Stored every message in a buffer. Grew without limit.
    
    from langchain.memory import ConversationBufferWindowMemory
    memory = ConversationBufferWindowMemory(k=5)
    # Kept only the last k messages. Simple but loses early context.
    
    from langchain.memory import ConversationSummaryMemory
    memory = ConversationSummaryMemory(llm=llm)
    # Used a model to summarize old messages. Extra cost per summary.
  
  MODERN EQUIVALENTS:
  
    Manual list  → For simple chains and chatbots (Lesson 07, Part 2)
    trim_messages → For managing context window limits (Lesson 07, Part 3)
    MemorySaver  → For agents with stateful multi-turn conversations (Part 4)
    SqliteSaver  → For production agents (persists across restarts)
    
  If you're migrating old code:
    ConversationBufferMemory → manual list
    ConversationBufferWindowMemory → trim_messages with strategy="last"
    ConversationSummaryMemory → trim_messages with a summarization step
""")


# ── 8. Building a real chat interface ────────────────────────────────────────
print("\n--- Part 8: Building a real conversational loop ---")
print("(This demonstrates a production-ready pattern)")


def build_chat_session(session_id: str):
    """Returns a function that maintains a conversation in a session."""
    history = []
    system = SystemMessage(
        content="You are a coding assistant specializing in Python. "
        "Remember what the user is working on throughout the conversation."
    )

    def chat(user_input: str) -> str:
        history.append(HumanMessage(content=user_input))

        # Trim if history is getting long
        trimmed_history = (
            trim_messages(
                history,
                max_tokens=3000,
                strategy="last",
                token_counter=model,
                allow_partial=False,
                start_on="human",
            )
            if len(history) > 10
            else history
        )

        response = model.invoke([system] + trimmed_history)
        history.append(response)
        return response.content

    return chat


# Demo the real pattern
coding_chat = build_chat_session("demo_session")

coding_turns = [
    "I'm building a FastAPI app and need help.",
    "I want to add user authentication with JWT tokens.",
    "What's the most important thing to remember about what I'm building?",  # tests memory
]

print("Coding assistant with memory:")
for turn in coding_turns:
    print(f"\nUser: {turn}")
    response = coding_chat(turn)
    print(f"Assistant: {response[:200]}...")
