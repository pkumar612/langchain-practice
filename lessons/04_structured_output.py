"""
LESSON 04: Structured Output — Getting Real Data from AI
=========================================================
Concepts covered:
  - Why you need structured output (not just raw text)
  - Pydantic models as schemas
  - model.with_structured_output() — the modern approach
  - Field descriptions: how the AI uses them
  - Nested Pydantic models for complex structures
  - Optional fields and default values
  - JsonOutputParser for models that don't support tool calling
  - Using structured output in a full chain

Run this file:
  python lessons/04_structured_output.py
"""

from dotenv import load_dotenv

load_dotenv()

from typing import Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser


model = ChatOpenAI(model="gpt-5-nano", temperature=0)

print("=" * 60)
print("LESSON 04: Structured Output")
print("=" * 60)

# ── 1. The problem: AI returns free text ──────────────────────────────────────
print("\n---- Part 1: The unstructured problem ---")

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

unstructured_chain = ChatPromptTemplate.from_messages(
    ([("human", "Review the movie: {movie}")]) | model | StrOutputParser()
)

raw = unstructured_chain.invoke({"movie": "Inception"})

print(f"Raw text( hard to use in code):\n  {raw[:200]}...\n")

# How do you extract the rating? The pros? The cons?
# You'd need to parse a free-form string — fragile and error-prone


# ── 2. Define a Pydantic model as your schema ─────────────────────────────────
#
# Pydantic models define the EXACT structure you want back.
# Field(description=...) is crucial — the AI reads these to understand each field.


class MovieReview(BaseModel):
    title: str = Field(description="The exact title of the movie")
    year: int = Field(description="Year the movie was released")
    rating: float = Field(description="Rating from 0.0 to 10.0", ge=0, le=10)
    genre: list[str] = Field(
        description="List of genre tags e.g. ['sci-fi', 'thriller']"
    )
    pros: list[str] = Field(description="List of positive aspects of the movie")
    cons: list[str] = Field(description="List of negative aspects or criticisms")
    summary: str = Field(description="One sentence summary of the review")
    recommended: bool = Field(description="True if you recommend this movie")


print("Schema defined. Fields")
for name, field in MovieReview.model_fields.items():
    print(f"  {name}: {field.annotation} — {field.description}")


# ── 3. model.with_structured_output() ────────────────────────────────────────
#
# This binds the schema to the model. Under the hood, LangChain converts the
# Pydantic model to a tool schema and tells the AI to output matching JSON.
#
print("\n--- Part 3: with_structured_output() ---")

structured_model = model.with_structured_output(MovieReview)

# Now invoke with a plain string (no list of messages needed)
review = structured_model.invoke("Review the movie Inception (2010)")

# review is a REAL Python object, not a string
print(f"Type: {type(review)}")
print(f"\nTitle:       {review.title}")
print(f"Year:        {review.year}")
print(f"Rating:      {review.rating}/10")
print(f"Genres:      {', '.join(review.genre)}")
print(f"Recommended: {review.recommended}")
print(f"Pros:")
for pro in review.pros:
    print(f"  + {pro}")
print(f"Cons:")
for con in review.cons:
    print(f"  - {con}")
print(f"Summary:     {review.summary}")


# ── 4. Using it in a chain ────────────────────────────────────────────────────
print("\n--- Part 4: Structured output in a chain ---")

review_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a professional film critic. Be analytical and fair."),
        ("human", "Write a detailed review of: {movie}"),
    ]
)

# Use the structured model in a pipe chain
review_chain = review_prompt | structured_model
#                              ↑ this is already a Runnable with the schema bound

review2 = review_chain.invoke({"movie": "The Matrix (1999)"})
print(f"Matrix rating: {review2.rating}/10")
print(f"Summary: {review2.summary}")


# ── 5. Nested Pydantic models ─────────────────────────────────────────────────
#
# Pydantic models can contain other Pydantic models — great for complex data
#
print("\n--- Part 5: Nested models ---")


class Person(BaseModel):
    name: str = Field(description="Full name of the person")
    role: str = Field(description="Their role or job title")
    birth_year: Optional[int] = Field(
        default=None, description="Year of birth if known"
    )


class BookSummary(BaseModel):
    title: str = Field(description="Book title")
    author: Person = Field(description="Author details")  # nested!
    themes: list[str] = Field(description="Main themes of the book")
    difficulty: str = Field(
        description="Reading difficulty: 'easy', 'medium', or 'hard'"
    )
    page_count: Optional[int] = Field(
        default=None, description="Approximate page count if known"
    )


book_model = model.with_structured_output(BookSummary)
book = book_model.invoke("Summarize the book '1984' by George Orwell")

print(f"Title:      {book.title}")
print(f"Author:     {book.author.name} ({book.author.role})")
print(f"Born:       {book.author.birth_year}")
print(f"Themes:     {', '.join(book.themes)}")
print(f"Difficulty: {book.difficulty}")

# ── 6. Classification with Literal types ──────────────────────────────────────
#
# Constrain the AI to specific choices — perfect for classification tasks
#
print("\n--- Part 6: Classification ---")

from typing import Literal


class SentimentAnalysis(BaseModel):
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    confidence: float = Field(description="Confidence from 0.0 to 1.0", ge=0, le=1)
    emotion: Literal[
        "joy", "anger", "sadness", "fear", "surprise", "disgust", "neutral"
    ]
    key_phrases: list[str] = Field(
        description="2-4 phrases that indicate the sentiment"
    )


sentiment_model = model.with_structured_output(SentimentAnalysis)

texts = [
    "I absolutely love this product! Best purchase I've ever made!",
    "This is the worst experience I've ever had. Completely broken.",
    "The product works as described. Nothing special, nothing bad.",
    "I love the design but the performance is terrible. Very mixed feelings.",
]

for text in texts:
    result = sentiment_model.invoke(f"Analyze the sentiment of: '{text}'")
    print(f"\n  Text: {text[:50]}...")
    print(f"  Sentiment: {result.sentiment} ({result.confidence:.0%} confident)")
    print(f"  Emotion:   {result.emotion}")
    print(f"  Key phrases: {result.key_phrases}")


# ── 7. Extracting data from documents ─────────────────────────────────────────
#
# One of the most valuable uses: extract structured data from messy text
#
print("\n--- Part 7: Information extraction ---")


class ContactInfo(BaseModel):
    name: str = Field(description="Full name of the person")
    email: Optional[str] = Field(default=None, description="Email address if present")
    phone: Optional[str] = Field(default=None, description="Phone number if present")
    company: Optional[str] = Field(
        default=None, description="Company name if mentioned"
    )
    city: Optional[str] = Field(default=None, description="City if mentioned")


extract_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extract contact information from the text. Only include information that is explicitly stated.",
        ),
        ("human", "{text}"),
    ]
)

contact_model = model.with_structured_output(ContactInfo)
extract_chain = extract_prompt | contact_model

messy_text = """
Hey, just wanted to pass along Sarah Chen's info. She's the lead developer at Nexus Corp
over in Austin. You can reach her at sarah.chen@nexuscorp.com or give her a ring at
(512) 867-5309. She's excited to discuss the partnership.
"""

contact = extract_chain.invoke({"text": messy_text})
print(f"Name:    {contact.name}")
print(f"Email:   {contact.email}")
print(f"Phone:   {contact.phone}")
print(f"Company: {contact.company}")
print(f"City:    {contact.city}")
