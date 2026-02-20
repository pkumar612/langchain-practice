"""
LESSON 05: Tools — Giving AI the Ability to Act
=================================================
Concepts covered:
  - What tools are and why they matter
  - The @tool decorator — the simplest way to create a tool
  - Why docstrings are critical (the AI reads them)
  - Type hints as the input schema
  - model.bind_tools() — attaching tools to a model
  - How the model returns tool_calls (it doesn't execute tools itself!)
  - Manually executing tool calls and passing results back
  - Class-based tools with BaseTool (for complex tools)
  - Tool errors and how to handle them

Run this file:
  python lessons/05_tools.py
"""

from dotenv import load_dotenv

load_dotenv()

import json
import random
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool, BaseTool
from langchain_core.messages import HumanMessage, ToolMessage

model = ChatOpenAI(model="gpt-5-nano", temperature=0)

print("=" * 60)
print("LESSON 05: Tools")
print("=" * 60)


# ── 1. Creating tools with @tool ──────────────────────────────────────────────
#
# Three things that MATTER:
#   1. Function name  → becomes the tool's name (the AI uses this)
#   2. Docstring      → becomes the tool's description (the AI READS THIS to
#                       decide WHEN to use the tool — be very specific!)
#   3. Type hints     → define the input schema (the AI uses these too)
#

print("\n--- Part 1: Creating tools ---")


@tool
def get_weather(city: str) -> str:
    """Get the current weather conditions for a city.
    Use this when the user asks about weather, temperature, or conditions
    in a specific location. Always use this before giving weather advice."""
    # In a real app, you'd call a weather API here
    weather_data = {
        "London": "14°C, cloudy with light rain",
        "Tokyo": "22°C, sunny and clear",
        "New York": "18°C, partly cloudy",
        "Sydney": "25°C, sunny",
        "Paris": "16°C, overcast",
    }
    return weather_data.get(city, f"Weather data unavailable for {city}")


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """Get the current date and time for a given timezone.
    Use when the user asks what time or date it is.
    Supported timezones: UTC, US/Eastern, US/Pacific, Europe/London, Asia/Tokyo"""
    # Simplified — real version would use pytz
    now = datetime.now(timezone.utc)
    return f"Current time in {timezone}: {now.strftime('%Y-%m-%d %H:%M:%S')} (UTC reference)"


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.
    Use this for any arithmetic, percentages, or mathematical calculations.
    Input should be a valid Python math expression like '2 + 2' or '15 * 0.20'.
    Do NOT use for complex statistics or graphing."""
    try:
        # Safe evaluation — only allows math operations
        allowed_chars = set("0123456789+-*/().,% ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Only basic math operations are allowed"
        result = eval(expression)  # noqa — safe because we validate chars above
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error evaluating '{expression}': {str(e)}"


# Inspect a tool — the AI sees this metadata
print(f"Tool name:        {get_weather.name}")
print(f"Tool description: {get_weather.description}")
print(
    f"Tool schema:      {json.dumps(get_weather.args_schema.model_json_schema(), indent=2)}"
)


# You can also call a tool directly (just a function under the hood)
print(f"\nDirect call: {get_weather.invoke({'city': 'Tokyo'})}")


# ── 2. bind_tools() — attach tools to a model ────────────────────────────────
#
# This tells the model WHAT tools are available.
# The model will decide WHETHER to use them based on the conversation.
#
print("\n--- Part 2: bind_tools() ---")

tools = [get_weather, get_current_time, calculate]
model_with_tools = model.bind_tools(tools)

# Ask something that requires a tool
response = model_with_tools.invoke(
    [HumanMessage(content="What's the weather like in London right now?")]
)


print(f"Response type:      {type(response).__name__}")
print(f"Content (text):     '{response.content}'")  # often empty when tool needed
print(f"Tool calls:         {response.tool_calls}")  # ← THIS is what the model returns


# ── 3. Understanding tool_calls ────────────────────────────────────────────────
#
# CRITICAL INSIGHT: The AI model does NOT execute tools.
# It returns a tool_calls list saying "I want to call this tool with these args."
# YOUR code executes the actual tool and passes the result back.
#

print("\n--- Part 3: Understanding the tool call response ---")

response = model_with_tools.invoke(
    [HumanMessage(content="What's 15% of 847, and what time is it?")]
)

if response.tool_calls:
    print(f"Model wants to call {len(response.tool_calls)} tool(s):")
    for tc in response.tool_calls:
        print(f"  Tool: {tc['name']}")
        print(f"  Args: {tc['args']}")
        print(f"  ID:   {tc['id']}")
else:
    print(f"No tool calls. Direct answer: {response.content}")


# ── 4. The full tool execution loop ───────────────────────────────────────────
#
# To actually USE the tools, you need to:
# 1. Send the user message to the model
# 2. The model says "call this tool"
# 3. You execute the tool
# 4. You send the result back as a ToolMessage
# 5. The model generates a final response using the tool result
#
print("\n--- Part 4: Full tool execution loop ---")


def run_tool_loop(user_message: str) -> str:
    """Execute a complete tool-calling loop."""
    # Build a lookup dict for fast tool execution
    tool_map = {t.name: t for t in tools}

    # Step 1: Send message to model
    messages = [HumanMessage(content=user_message)]
    response = model_with_tools.invoke(messages)
    messages.append(response)  # add AI response (with tool_calls) to history

    # Step 2: Execute any tool calls
    while response.tool_calls:
        print(f"  [Executing {len(response.tool_calls)} tool call(s)...]")

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            print(f"    → {tool_name}({tool_args})")

            # Execute the tool
            tool_result = tool_map[tool_name].invoke(tool_args)
            print(f"    ← {tool_result}")

            # Add the result as a ToolMessage (MUST include tool_call_id)
            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_id,
                )
            )

        # Step 3: Let the model respond with the tool results in context
        response = model_with_tools.invoke(messages)
        messages.append(response)

    return response.content


print("\nQuery: 'What's 234 * 17 and what's the weather in Paris?'")
answer = run_tool_loop("What's 234 * 17 and what's the weather in Paris?")
print(f"\nFinal answer: {answer}")

print("\nQuery: 'What time is it and what's the weather in Tokyo?'")
answer2 = run_tool_loop("What time is it and what's the weather in Tokyo?")
print(f"\nFinal answer: {answer2}")


# ── 5. The importance of good vs bad descriptions ─────────────────────────────
print("\n--- Part 5: Good vs bad tool descriptions ---")


@tool
def bad_tool(x: str) -> str:
    """Processes x."""  # TERRIBLE — what does this do? when should AI use it?
    return f"processed: {x}"


@tool
def good_tool(product_name: str) -> str:
    """Look up the price and availability of a product in our inventory.
    Use this ONLY when the user asks about product pricing, stock levels,
    or whether a specific item is available. Do not use for general questions.
    Input should be the exact product name as the user stated it."""
    return f"{product_name}: $29.99, In Stock (47 units)"


print(f"Bad tool description:  '{bad_tool.description}'")
print(f"Good tool description: '{good_tool.description}'")
print("\nThe AI reads the description to decide WHEN and HOW to use each tool.")
print("Vague descriptions → wrong tool selection → wrong answers.")


# ── 6. Class-based tools (BaseTool) ───────────────────────────────────────────
#
# For complex tools that need state, configuration, or multiple methods,
# use the class-based approach with BaseTool
#
print("\n--- Part 6: Class-based tools ---")

from typing import Type
from pydantic import BaseModel, Field


class StockLookupInput(BaseModel):
    ticker: str = Field(description="Stock ticker symbol e.g. AAPL, MSFT, GOOG")
    metric: str = Field(
        description="What to look up: 'price', 'volume', or 'market_cap'"
    )


class StockLookupTool(BaseTool):
    name: str = "stock_lookup"
    description: str = (
        "Look up real-time stock market data for a given ticker symbol. "
        "Use when the user asks about stock prices, trading volume, or market capitalization. "
        "Always use the official ticker symbol (e.g., AAPL for Apple, not 'Apple stock')."
    )
    args_schema: Type[BaseModel] = StockLookupInput

    # Class-based tools can hold state
    api_key: str = "demo-key"

    def _run(self, ticker: str, metric: str) -> str:
        """Synchronous implementation."""
        # Simulated data — real version calls an API
        fake_data = {
            "AAPL": {
                "price": "$189.42",
                "volume": "62.3M shares",
                "market_cap": "$2.94T",
            },
            "MSFT": {
                "price": "$378.91",
                "volume": "18.7M shares",
                "market_cap": "$2.81T",
            },
            "GOOGL": {
                "price": "$171.23",
                "volume": "25.1M shares",
                "market_cap": "$2.13T",
            },
        }

        if ticker not in fake_data:
            return f"Ticker '{ticker}' not found in our system"

        if metric not in fake_data[ticker]:
            return f"Metric '{metric}' not supported. Use: price, volume, market_cap"

        return f"{ticker} {metric}: {fake_data[ticker][metric]}"

    async def _arun(self, ticker: str, metric: str) -> str:
        """Async implementation — same logic for now."""
        return self._run(ticker, metric)


# Use the class-based tool
stock_tool = StockLookupTool()
print(f"Tool name: {stock_tool.name}")
print(f"Direct call: {stock_tool.invoke({'ticker': 'AAPL', 'metric': 'price'})}")

# Use it with a model
model_with_stock = model.bind_tools([stock_tool])
result = run_tool_loop.__wrapped__ if hasattr(run_tool_loop, "__wrapped__") else None

# Quick test
messages = [HumanMessage(content="What's Microsoft's current stock price?")]
response = model_with_stock.invoke(messages)
if response.tool_calls:
    tc = response.tool_calls[0]
    tool_result = stock_tool.invoke(tc["args"])
    print(f"Stock lookup result: {tool_result}")
