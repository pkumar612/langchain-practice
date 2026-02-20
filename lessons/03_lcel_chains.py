"""
LESSON 03: LCEL — The Pipe Operator and Runnable Chains
=========================================================
Concepts covered:
  - The Runnable interface: what it means that everything shares the same contract
  - The | pipe operator to compose chains
  - StrOutputParser — extracting plain text from AIMessage
  - RunnablePassthrough — keeping the original input alongside transformations
  - RunnableParallel — running multiple chains at the same time
  - RunnableLambda — wrapping any Python function as a Runnable
  - .batch() for processing multiple inputs at once
  - .stream() for token-by-token output

Run this file:
  python lessons/03_lcel_chains.py
"""

from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
)


model = ChatOpenAI(model="gpt-5-nano", temperature=0.7)
print("=" * 60)
print("LESSON 02: Prompt Templates")
print("=" * 60)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant."),
        ("human", "Tell me a short joke about {topic}."),
    ]
)

# Old way: manually pass output of each step to the next
messages = prompt.format_messages(topic="Python")
response = model.invoke(messages)
text = response.content  # manually extract the string

print(f"Manual pipeline output:\n  {text}")


# ── 2. With LCEL — the pipe operator ─────────────────────────────────────────
#
# prompt   → takes a dict, returns List[BaseMessage]
# model    → takes List[BaseMessage], returns AIMessage
# parser   → takes AIMessage, returns str
#
# The | operator wires the output of the left side into the input of the right side.
#
print("\n--- Part 2: The pipe operator ---")

parser = StrOutputParser()  # extracts .content from an AIMessage → plain string

chain = prompt | model | parser
#         ↑       ↑       ↑
#    messages  AIMessage  str


result = chain.invoke({"topic": "cats"})  # pass a dict matching the template vars
print(f"LCEL chain output:\n  {result}")


# The chain itself is also a Runnable — same interface, same methods
print(f"\nChain type: {type(chain)}")

# ── 3. Streaming — token by token ─────────────────────────────────────────────
#
# .stream() returns a generator that yields output piece by piece.
# Essential for chatbots — users see text appearing rather than waiting.
#
print("\n--- Part 3: Streaming ---")

story_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a storyteller."),
        ("human", "Tell me a 3-sentence story about {subject}."),
    ]
)

story_chain = story_prompt | model | parser

print("Streaming output (each chunk appears as generated):")
print("  ", end="", flush=True)
for chunk in story_chain.stream({"subject": "a robot who learns to paint"}):
    print(chunk, end="", flush=True)  # print without newline, flush immediately
print()  # newline at the end

# ── 4. .batch() — process multiple inputs in parallel ─────────────────────────
#
# batch() sends all inputs and processes them concurrently — much faster than
# calling invoke() in a loop
#
print("\n--- Part 4: Batch processing ---")

joke_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "human",
            "Give me a one-liner joke about {topic}. Just the joke, no explanation.",
        ),
    ]
)
joke_chain = joke_prompt | model | parser

topics = [
    {"topic": "programmers"},
    {"topic": "coffee"},
    {"topic": "Monday mornings"},
    {"topic": "semicolons"},
]

print("Batching 4 joke requests simultaneously...")
jokes = joke_chain.batch(topics)
for topic_dict, joke in zip(topics, jokes):
    print(f"\n  [{topic_dict['topic']}]")
    print(f"  {joke}")


# ── 5. RunnablePassthrough — keep the original input ─────────────────────────
#
# Sometimes you need the original input value available alongside the
# transformed result. RunnablePassthrough passes the input through unchanged.
#
print("\n--- Part 5: RunnablePassthrough ---")

summary_prompt = ChatPromptTemplate.from_messages(
    [
        ("human", "Summarize this in one sentence: {text}"),
    ]
)

# This chain returns BOTH the original text AND the summary
chain_with_original = RunnableParallel(
    {
        "original": RunnablePassthrough(),  # passes {"text": ...} through unchanged
        "summary": summary_prompt | model | parser,  # processes and returns the summary
    }
)

long_text = "Machine learning is a subset of artificial intelligence that enables computers to learn from data and improve their performance on tasks without being explicitly programmed for each scenario."

result = chain_with_original.invoke({"text": long_text})
print(f"Original (first 60 chars): {result['original']['text'][:60]}...")
print(f"Summary:  {result['summary']}")


# ── 6. RunnableParallel — run chains concurrently ────────────────────────────
#
# Pass a dict of chains — they all run simultaneously with the same input.
# The result is a dict with the same keys, each holding its chain's output.
#
print("\n--- Part 6: RunnableParallel (concurrent) ---")

subject_prompt_formal = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a formal academic writer."),
        ("human", "Describe {topic} in one sentence."),
    ]
)
subject_prompt_casual = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a casual blogger writing for beginners."),
        ("human", "Describe {topic} in one sentence."),
    ]
)
subject_prompt_poetic = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a poet."),
        ("human", "Describe {topic} in one sentence."),
    ]
)

parallel_chain = RunnableParallel(
    {
        "formal": subject_prompt_formal | model | parser,
        "casual": subject_prompt_casual | model | parser,
        "poetic": subject_prompt_poetic | model | parser,
    }
)

print("Running 3 chains concurrently for 'machine learning'...")
results = parallel_chain.invoke({"topic": "machine learning"})

print(f"\n  FORMAL:  {results['formal']}")
print(f"\n  CASUAL:  {results['casual']}")
print(f"\n  POETIC:  {results['poetic']}")


# ── 7. RunnableLambda — any Python function becomes a Runnable ────────────────
#
# Wrap any Python function with RunnableLambda to use it in a chain.
# The function receives the output of the previous step.
#
print("\n--- Part 7: RunnableLambda ---")


def add_word_count(text: str) -> dict:
    """Add word count metadata to the output."""
    word_count = len(text.split())
    return {
        "content": text,
        "word_count": word_count,
        "is_long": word_count > 50,
    }


def format_for_display(data: dict) -> str:
    """Format the dict as a readable string."""
    label = "LONG" if data["is_long"] else "SHORT"
    return f"[{label} — {data['word_count']} words]\n{data['content']}"


analysis_prompt = ChatPromptTemplate.from_messages(
    [
        ("human", "Explain {concept} briefly."),
    ]
)

full_chain = (
    analysis_prompt
    | model
    | parser  # AIMessage → str
    | RunnableLambda(add_word_count)  # str → dict
    | RunnableLambda(format_for_display)  # dict → formatted str
)

result = full_chain.invoke({"concept": "neural networks"})
print(result)


# ── 8. RunnablePassthrough.assign() — add fields to the input dict ────────────
#
# .assign() is a shortcut for adding computed values to the input dict
# while keeping all existing values. Very useful in RAG chains.
#
print("\n--- Part 8: RunnablePassthrough.assign() ---")

word_counter = RunnableLambda(lambda x: len(x["text"].split()))

enriched_chain = RunnablePassthrough.assign(
    word_count=word_counter,  # adds "word_count" key to the dict
)

result = enriched_chain.invoke({"text": "The quick brown fox jumps over the lazy dog"})
print(f"Original text:  {result['text']}")
print(f"Word count added: {result['word_count']}")
