"""
LESSON 02: Prompt Templates
============================
Concepts covered:
  - Why prompt templates exist (reusability, no string formatting bugs)
  - ChatPromptTemplate.from_messages()
  - Filling variables with .format_messages() and .invoke()
  - MessagesPlaceholder for conversation history
  - Few-shot prompting — teaching the AI by example

Run this file:
  python lessons/02_prompt_templates.py
"""

from dotenv import load_dotenv

load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    FewShotChatMessagePromptTemplate,
)
from langchain_core.messages import HumanMessage, AIMessage

model = ChatOpenAI(model="gpt-5-nano", temperature=0)
print("=" * 60)
print("LESSON 02: Prompt Templates")
print("=" * 60)

# ── 1. The problem without templates ──────────────────────────────────────────
#
# Without templates, you'd format strings manually — error-prone and not reusable
#
print("\n--- Part 1: The old (bad) way ---")

language = "Spanish"
text = "Hello, how are you?"
message_content = f"Translate the following to {language}: {text}"
print(f"Manually built string: '{message_content}'")

# ── 2. ChatPromptTemplate.from_messages() ─────────────────────────────────────
#
# Templates use {variable_name} placeholders
# Pass a list of (role, content) tuples — cleaner than constructing message objects
#
print("\n--- Part 2: Basic prompt template ---")

translate_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an expert translator. Translate accurately and naturally."),
        ("human", "Translate the following to {language}: {text}"),
    ]
)


# .format_messages() fills variables and returns a list of message objects
filled_messages = translate_prompt.format_messages(
    language="French", text="The weather is beautiful today"
)

print("Filled template produces these messages")
for msg in filled_messages:
    print(f" {type(msg).__name__}: {message_content}")

# Now invoke thee model with those messages
response = model.invoke(filled_messages)
print(f"\nTranslation: {response.content}")

# Reuse the same template with different variables - this is the point

response2 = model.invoke(
    translate_prompt.format_messages(language="Japanese", text="I love Programming")
)
print(f"Japanese: {response2.content}")


# ── 3. Template variables can go anywhere ─────────────────────────────────────
print("\n--- Part 3: Variables in system message too ---")

persona_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", " You are a {persona}. Keep all responses under 2 sentences."),
        ("human", "{question}"),
    ]
)

personas = ["medieval knight", "surfer dude", "Victorian Scientist"]
question = "What do you think about artificial intelligence?"

for persona in personas:
    response = model.invoke(
        persona_prompt.format_messages(persona=persona, question=question)
    )

    print(f"\n {persona.upper()}:")
    print(f" {response.content}")

# ── 4. MessagesPlaceholder — inserting conversation history ───────────────────
#
# For chatbots, you need to inject the full conversation history.
# MessagesPlaceholder creates a slot where a LIST of messages gets inserted.
#
print("\n--- Part 4: MessagesPlaceholder for chat history ---")

chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", " you are a helpful assistant. Be concise"),
        MessagesPlaceholder(
            "chat_history"
        ),  # ← this slot gets filled with the history list
        ("human", "{question}"),
    ]
)

# Simulate a conversation history
history = [
    HumanMessage(content="My favorite color is blue."),
    AIMessage(
        content="That's a great color! Blue is often associated with calm and trust."
    ),
    HumanMessage(content="My name is Jordan."),
    AIMessage(content="Nice to meet you, Jordan!"),
]

messages = chat_prompt.format_messages(
    chat_history=history, question="What is my name and what's my favourite color?"
)

response = model.invoke(messages)
print(f"With history:{response.content}")


# ── 5. Few-shot prompting ─────────────────────────────────────────────────────
#
# Show the AI example question/answer pairs to teach it a PATTERN to follow.
# Dramatically improves accuracy on specific formatting or reasoning tasks.
#

print("\n--- Part 5: Few-shot prompting ---")
# Define some examples — question/answer pairs that show the desired pattern
examples = [
    {"input": "2 + 2", "output": "4 | This is basic addition."},
    {"input": "10 - 3", "output": "7 | This is basic subtraction."},
    {"input": "5 * 6", "output": "30 | This is basic multiplication."},
]

# Template for each individual example
example_prompt = ChatPromptTemplate.from_messages(
    [
        ("human", "{input}"),
        ("ai", "{output}"),
    ]
)

# Assemble the few-shot template
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)


# Combine with a full prompt
final_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a math tutor. Always format your answer as: RESULT | EXPLANATION",
        ),
        few_shot_prompt,  # ← examples get injected here
        ("human", "{input}"),
    ]
)

# Now the AI has learned our exact format from the examples
response = model.invoke(final_prompt.format_messages(input="144 / 12"))
print(f"Few-shot result: {response.content}")
# Should follow the "RESULT | EXPLANATION" pattern shown in examples

response2 = model.invoke(final_prompt.format_messages(input="7 ** 2"))
print(f"Another result:  {response2.content}")


print("\n--- TODO 1: Code Reviewer Template ---")

code_review_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert {language} code reviewer. Analyze the code for bugs, style issues, and potential improvements. Be constructive and specific.",
        ),
        ("human", "Please review this {language} code:\n\n```{language}\n{code}\n```"),
    ]
)

# Test with a Python function
test_code = """
def calculate_average(numbers):
    total = 0
    for i in range(len(numbers)):
        total = total + numbers[i]
    return total / len(numbers)
"""

response = model.invoke(
    code_review_prompt.format_messages(language="Python", code=test_code)
)
