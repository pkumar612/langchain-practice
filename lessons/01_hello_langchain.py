# %% [markdown]
"""
LESSON 01: Hello LangChain — Models and Messages
=================================================
Concepts covered:
  - Loading environment variables
  - Creating a ChatOpenAI model
  - The three message types: SystemMessage, HumanMessage, AIMessage
  - model.invoke() — the fundamental call
  - Reading the response object
  - Temperature: what it does and when to change it
"""

# %% Setup and imports
import os
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Create model (shared across cells)
model = ChatOpenAI(
    model="gpt-5-nano",
    temperature=0,
)

print("=" * 60)
print("LESSON 01: Hello LangChain")
print("=" * 60)

# %% Part 1: Single message
print("\n--- Part 1: Single message ---")

response = model.invoke([HumanMessage(content="What is 2+2? Answer in one word.")])

print(f"Type: {type(response)}")
print(f"Content: {response.content}")

# %% Part 2: System + Human messages
print("\n--- Part 2: System + Human messages ---")

messages = [
    SystemMessage(
        content="you are a pirate. Respond in pirate speak. Keep answers brief"
    ),
    HumanMessage(content="What is the capital of England"),
]

response = model.invoke(messages)
print(f"pirate says: {response.content}")

# %% Part 3: Multi-turn conversation
print("\n--- Part 3: Multi-turn conversation ---")

conversation = [
    SystemMessage(content="You are a helpful assistant. Be concise."),
    HumanMessage(content="My name is Alex."),
]

# Turn 1
response_1 = model.invoke(conversation)
print(f"Turn 1 AI: {response_1.content}")

# Add to history and ask follow-up
conversation.append(response_1)
conversation.append(HumanMessage(content="What is my name?"))

# Turn 2
response_2 = model.invoke(conversation)
print(f"Turn 2 AI: {response_2.content}")

# %% Part 4: Token usage
print("\n--- Part 4: Token usage ---")

response = model.invoke([HumanMessage(content="Explain recursion in one sentence.")])
print(f"Answer:        {response.content}")
print(f"Input tokens:  {response.usage_metadata['input_tokens']}")
print(f"Output tokens: {response.usage_metadata['output_tokens']}")
print(f"Total tokens:  {response.usage_metadata['total_tokens']}")

# %% Part 5: Temperature comparison
print("\n--- Part 5: Temperature comparison ---")

question = [HumanMessage(content="Give me a one-word synonym for 'happy'")]

cold_model = ChatOpenAI(model="gpt-5-nano", temperature=0)
hot_model = ChatOpenAI(model="gpt-5-nano", temperature=1.5)

print("Temperature 0 (deterministic):")
for i in range(3):
    print(f"  Run {i + 1}: {cold_model.invoke(question).content}")

print("Temperature 1.5 (creative):")
for i in range(3):
    print(f"  Run {i + 1}: {hot_model.invoke(question).content}")
