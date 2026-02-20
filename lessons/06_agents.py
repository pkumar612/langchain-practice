"""
LESSON 06: Agents — AI That Thinks and Acts Dynamically
=========================================================
Concepts covered:
  - What makes an agent different from a chain
  - The ReAct loop: Reason → Act → Observe → Repeat
  - create_react_agent from langgraph (the modern standard in 0.2/0.3)
  - System prompts for agents
  - Streaming agent output (thinking + actions in real time)
  - Limiting max iterations to prevent infinite loops
  - When to use an agent vs. a chain (important!)

Note: This lesson uses the current recommended API (langgraph).
If you're on LangChain 1.0, `from langchain.agents import create_agent` is also available.

Run this file:
  python lessons/06_agents.py
"""

from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

# The modern agent runner as of langchain 0.2/0.3
from langchain.agents import create_agent

model = ChatOpenAI(model="gpt-5-nano", temperature=0)

print("=" * 60)
print("LESSON 05: Tools")
print("=" * 60)


# ── 1. Agent vs Chain — the fundamental difference ────────────────────────────
print("\n--- Part 1: Chain vs Agent ---")
print("""
  CHAIN: Fixed steps. Input → Step1 → Step2 → Step3 → Output.
         You decide the workflow at coding time.
         Fast, predictable, cheap.
         Use when: the steps never change.
  
  AGENT: Dynamic steps. The AI decides what to do next at runtime.
         The AI looks at the question, picks tools, checks results, repeats.
         Slower, less predictable, more expensive.
         Use when: you can't know the steps in advance.
  
  Example: "What's 2+2?" → use a chain, it's always the same.
  Example: "Research this topic and write a summary" → use an agent,
           it needs to decide HOW MANY searches to run and what to look for.
""")

# ── 2. Define tools for the agent ─────────────────────────────────────────────
print("\n--- Part 2: Defining agent tools ---")


@tool
def search_web(query: str) -> str:
    """Search the web for current information on a topic.
    Use when you need facts, news, or information you don't already have.
    Input should be a clear, specific search query."""
    # Simulated web search — in real apps use DuckDuckGoSearchRun or Tavily
    results = {
        "population of Tokyo": "Tokyo's population is approximately 13.96 million (city proper) or 37.4 million in the greater metro area.",
        "current bitcoin price": "Bitcoin is currently trading around $67,000 USD (note: simulated data).",
        "python creator": "Python was created by Guido van Rossum, first released in 1991.",
        "capital of Australia": "The capital of Australia is Canberra, not Sydney as many assume.",
        "weather tokyo": "Tokyo: 22°C, partly cloudy, 65% humidity.",
    }
    # Simple fuzzy match for demo purposes
    query_lower = query.lower()
    for key, value in results.items():
        if any(word in query_lower for word in key.split()):
            return value
    return f"Search results for '{query}': No specific data available (simulated environment)."


@tool
def get_population(city: str) -> str:
    """Get the population of a city.
    Use specifically when asked about population size or demographics.
    Input should be just the city name."""
    populations = {
        "Tokyo": "13.96 million (city) / 37.4 million (metro)",
        "New York": "8.3 million (city) / 20.1 million (metro)",
        "London": "9.7 million (city) / 14.8 million (metro)",
        "Sydney": "5.3 million (city) / 5.3 million (metro)",
        "Mumbai": "12.4 million (city) / 20.7 million (metro)",
        "São Paulo": "12.3 million (city) / 21.8 million (metro)",
    }
    return populations.get(city, f"Population data not available for {city}")


@tool
def get_country_capital(country: str) -> str:
    """Get the capital city of a country.
    Use when asked about national capitals or to identify where a government is based."""
    capitals = {
        "Australia": "Canberra",
        "Japan": "Tokyo",
        "France": "Paris",
        "Brazil": "Brasília",  # not Rio!
        "Canada": "Ottawa",  # not Toronto!
        "Germany": "Berlin",
    }
    return capitals.get(country, f"Capital not found for {country}")


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression.
    Use for any arithmetic calculations.
    Input: valid Python math expression like '2 + 2' or '13.96 * 1000000'."""
    try:
        allowed_chars = set("0123456789+-*/().,% ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Only basic math operations allowed"
        result = eval(expression)  # noqa
        return f"{expression} = {result:,}"
    except Exception as e:
        return f"Error: {e}"


tools = [search_web, get_population, get_country_capital, calculate]
print(f"Tools ready: {[t.name for t in tools]}")


# ── 3. Create an agent ────────────────────────────────────────────────────────
#
# create_react_agent implements the ReAct (Reason + Act) loop:
#   1. Model receives the question and available tools
#   2. Model decides: answer directly OR call a tool
#   3. If tool called: execute it, feed result back
#   4. Repeat until model gives a final answer (no more tool calls)
#
print("\n--- Part 3: Creating and running an agent ---")

agent = create_agent(
    model=model,
    tools=tools,
    state_modifier=(
        "You are a helpful research assistant. "
        "Always use tools to look up facts rather than guessing. "
        "When you have all the information needed, provide a clear, concise answer."
    ),
)


# Simple invocation
print("Query: 'What is the capital of Australia and what is its population?'")
print("(Watch how the agent uses multiple tools...)\n")

result = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="What is the capital of Australia and what is its population?"
            )
        ]
    }
)


# The result is a dict with a "messages" key containing the full conversation
messages = result["messages"]
print(f"Total messages in conversation: {len(messages)}")
print(f"\nFinal answer: {messages[-1].content}")


# ── 4. Seeing the full reasoning trace ───────────────────────────────────────
print("\n--- Part 4: The full agent trace ---")

result = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="What's the population of Tokyo? How many times larger is that than New York's population?"
            )
        ]
    }
)


print("Full message trace:")
for i, msg in enumerate(result["messages"]):
    msg_type = type(msg).__name__
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        print(f"\n  [{i}] {msg_type}: wants to call {len(msg.tool_calls)} tool(s)")
        for tc in msg.tool_calls:
            print(f"       → {tc['name']}({tc['args']})")
    elif msg_type == "ToolMessage":
        print(f"\n  [{i}] ToolMessage: {msg.content[:80]}...")
    else:
        content = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
        print(f"\n  [{i}] {msg_type}: {content}")


# ── 5. Streaming agent output ─────────────────────────────────────────────────
#
# For real applications, you want to stream the agent's thinking in real time.
# .stream() yields events as they happen — tool calls, intermediate responses,
# and the final answer all appear as they're generated.
#
print("\n--- Part 5: Streaming the agent ---")
print("Query: 'Who created Python, and what year was it released?'\n")
print("Live stream:")
print("-" * 40)

final_answer = ""
for chunk in agent.stream(
    {
        "messages": [
            HumanMessage(content="Who created Python, and what year was it released?")
        ]
    }
):
    # chunk is a dict — keys depend on what step just happened
    if "agent" in chunk:
        agent_msg = chunk["agent"]["messages"][0]
        if agent_msg.content:
            print(f"💬 Agent thinking: {agent_msg.content}")
        if hasattr(agent_msg, "tool_calls") and agent_msg.tool_calls:
            for tc in agent_msg.tool_calls:
                print(f"🔧 Calling tool: {tc['name']}({tc['args']})")

    elif "tools" in chunk:
        for tool_msg in chunk["tools"]["messages"]:
            print(f"📋 Tool result: {tool_msg.content[:80]}")

print("-" * 40)
# Get final answer from the last full result
final_result = agent.invoke(
    {
        "messages": [
            HumanMessage(content="Who created Python, and what year was it released?")
        ]
    }
)
print(f"\nFinal: {final_result['messages'][-1].content}")


# ── 6. Agent complexity demo — multi-step reasoning ─────────────────────────
print("\n--- Part 6: Multi-step reasoning ---")
print("This question requires multiple tool calls in sequence:\n")

complex_query = (
    "Find the populations of Tokyo and New York. "
    "Then calculate the total combined population in millions."
)

print(f"Query: '{complex_query}'\n")

result = agent.invoke({"messages": [HumanMessage(content=complex_query)]})

# Count how many tool calls were made
tool_call_count = sum(
    1
    for msg in result["messages"]
    if hasattr(msg, "tool_calls") and msg.tool_calls
    for _ in msg.tool_calls
)

print(f"Tool calls made: {tool_call_count}")
print(f"Final answer:    {result['messages'][-1].content}")


# ── 7. When NOT to use an agent ───────────────────────────────────────────────
print("\n--- Part 7: When to use a chain instead ---")
print("""
  USE A CHAIN WHEN:
    ✓ The steps are always the same
    ✓ Speed is critical (chains are much faster)
    ✓ Cost matters (fewer model calls)
    ✓ You need 100% predictable behavior
    ✓ Simple Q&A, summarization, translation, classification
  
  USE AN AGENT WHEN:
    ✓ You can't know the steps in advance
    ✓ The AI needs to decide HOW MANY times to use a tool
    ✓ Results from one step determine what to do next
    ✓ Complex research, planning, or multi-step problem solving
  
  The biggest mistake: building agents for everything.
  A simple chain is better 80% of the time.
""")
