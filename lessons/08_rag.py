"""
LESSON 08: RAG — Answering Questions from Your Own Data
=========================================================
Concepts covered:
  - What RAG is and why it matters
  - Document loaders (loading text data into LangChain)
  - Text splitting (chunking documents for embedding)
  - Embeddings — converting text to numbers that represent meaning
  - Vector stores — storing and searching embeddings (FAISS)
  - Similarity search — finding relevant chunks by meaning
  - Building a complete RAG chain with LCEL
  - MMR (Maximal Marginal Relevance) — diverse search results
  - Giving an agent a retriever as a tool

Run this file:
  python lessons/08_rag.py

Requirements for this lesson:
  pip install faiss-cpu pypdf
"""

from dotenv import load_dotenv

load_dotenv()

import os
from pathlib import Path
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


model = ChatOpenAI(model="gpt-5-nano", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
print("=" * 60)
print("LESSON 08: RAG — Retrieval-Augmented Generation")
print("=" * 60)


# ── 1. What RAG solves ────────────────────────────────────────────────────────
print("\n--- Part 1: The RAG problem ---")
print("""
    Without RAG:
      user: "what does our Q3 report say about revenue?"
      AI: " I donot have access to your Q3 report."(or worse: makes something up)
    
    With RAG: 
      1. Search your documents for content about " revenue" + "Q3"
      2. Hand those relevant chunks to the AI along with the question
      3. AI generates the answer GROUNDED in your actual data
      
    RAG works by storing your documents as embeddings( numbers representing meaning).
    When a question arrives, you find the most similar chunks and send them as context. """)

# ── 2. Creating sample documents ─────────────────────────────────────────────
#
# In a real app, you'd load PDFs, web pages, or databases.
# Here we create fake company docs as text to avoid API dependencies.
#
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)


# Write sample documents
(data_dir / "company_handbook.txt").write_text("""
ACME CORPORATION EMPLOYEE HANDBOOK — 2024 EDITION

VACATION POLICY
All full-time employees receive 15 days of paid vacation per year.
After 3 years of service, employees receive 20 days. After 5 years, 25 days.
Vacation days do not roll over between calendar years.
To request vacation, submit a request to your manager at least 2 weeks in advance.
Vacation requests during Q4 (October-December) require 4 weeks notice.

REMOTE WORK POLICY
Employees may work remotely up to 3 days per week with manager approval.
Remote work must be approved in writing via the HR portal.
Employees must be available during core hours: 10am-3pm in their local timezone.
All remote work requires a secure, private internet connection.

HEALTH BENEFITS
The company covers 80% of health insurance premiums for employees.
Dependents may be added at the employee's expense at group rates.
Dental and vision coverage is available at additional cost.
Benefits start on the first day of the month following your hire date.
Open enrollment runs every November for changes effective January 1st.

PERFORMANCE REVIEWS
Performance reviews are conducted semi-annually in June and December.
Employees receive written feedback from their direct manager.
Salary adjustments are considered during the December review cycle.
Employees who receive a rating below "Meets Expectations" twice in a row
may be placed on a Performance Improvement Plan (PIP).

PROFESSIONAL DEVELOPMENT
Each employee has a $2,000 annual budget for professional development.
This includes conferences, courses, books, and certifications.
Reimbursement requires pre-approval from your manager and receipts.
Unused development budget does not roll over to the next year.
""")

(data_dir / "product_faq.txt").write_text("""
ACME PRODUCT FAQ — Last Updated March 2024

Q: What is the return policy?
A: Products may be returned within 30 days of purchase for a full refund.
Items must be in original condition with all packaging. Digital products are non-refundable.
After 30 days, we offer store credit for defective items.

Q: How long does shipping take?
A: Standard shipping takes 5-7 business days within the continental US.
Express shipping (2 business days) is available for an additional $15.
International shipping takes 10-14 business days. Some countries may be subject to customs delays.
Orders over $100 qualify for free standard shipping.

Q: What payment methods do you accept?
A: We accept Visa, Mastercard, American Express, PayPal, and Apple Pay.
We do not accept cryptocurrency, money orders, or personal checks.
For orders over $500, bank wire transfer is also available.

Q: How do I track my order?
A: Once your order ships, you'll receive a tracking email within 24 hours.
Use the tracking number at our shipping partner's website or contact support@acme.com.
You can also log into your account to view order status in real time.

Q: What is your warranty policy?
A: All products come with a 1-year limited warranty covering manufacturer defects.
The warranty does not cover damage from misuse, accidents, or normal wear.
To make a warranty claim, contact support with your order number and a description of the issue.
Warranty replacements are shipped within 5-7 business days of claim approval.

Q: Do you offer bulk discounts?
A: Yes! Orders of 10+ units receive a 10% discount. Orders of 50+ units receive 20%.
Orders of 100+ units receive 25% off and a dedicated account manager.
Contact sales@acme.com for custom enterprise pricing.
""")

(data_dir / "technical_docs.txt").write_text("""
ACME API DOCUMENTATION v2.0

AUTHENTICATION
All API requests must include your API key in the Authorization header:
  Authorization: Bearer YOUR_API_KEY
API keys can be generated in the Developer Portal at api.acme.com/portal.
Keys expire after 90 days and must be rotated. Production keys require 2FA setup.

RATE LIMITS
Free tier: 100 requests per minute, 10,000 per day.
Pro tier: 1,000 requests per minute, 100,000 per day.
Enterprise tier: Unlimited requests with dedicated infrastructure.
Rate limit headers are returned with every response:
  X-RateLimit-Limit: 100
  X-RateLimit-Remaining: 87
  X-RateLimit-Reset: 1711929600

ENDPOINTS
GET /v2/products — List all products
  Parameters: category (optional), limit (default 20), offset (default 0)

GET /v2/products/{id} — Get a single product by ID

POST /v2/orders — Create a new order
  Required body: { "product_id": "...", "quantity": 1, "shipping_address": {...} }

GET /v2/orders/{id} — Get order status and tracking

WEBHOOKS
Configure webhooks to receive real-time notifications:
  order.created — fires when a new order is placed
  order.shipped — fires when the order ships (includes tracking number)
  order.delivered — fires when marked as delivered
  order.cancelled — fires when an order is cancelled
Webhook payloads are signed with your webhook secret for verification.

ERROR CODES
400 Bad Request — Invalid parameters. Check the error message for details.
401 Unauthorized — Invalid or expired API key.
404 Not Found — Resource does not exist.
429 Too Many Requests — Rate limit exceeded. Retry after the X-RateLimit-Reset time.
500 Internal Server Error — Our fault. Retry with exponential backoff.
""")

print(f"Creates sample documents in ./data/")
print(f"Files: {[f.name for f in data_dir.iterdir()]}")


# Load documents manually (or use PyPDFLoader, WebBaseLoader, etc. for real docs)
from langchain_community.document_loaders import TextLoader, DirectoryLoader

loader = DirectoryLoader(
    "data/",
    glob="*.txt",
    loader_cls=TextLoader,
)

documents = loader.load()
print(f"\nLoaded {len(documents)} document(s)")
for doc in documents:
    print(f"  {doc.metadata['source']} — {len(doc.page_content)} characters")


# ── 3. Text splitting ─────────────────────────────────────────────────────────
#
# Documents are too long to embed as a whole.
# Split them into smaller overlapping chunks.
#
# chunk_size: how many characters per chunk
# chunk_overlap: how many characters to repeat between chunks
#                (prevents important context from being cut at a boundary)
#
print("\n--- Part 3: Splitting documents ---")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # characters per chunk
    chunk_overlap=50,  # overlap between chunks
    length_function=len,
    separators=[
        "\n\n",
        "\n",
        " ",
        "",
    ],  # try to split on paragraphs first, then sentences
)

chunks = splitter.split_documents(documents)
print(f"Documents → Chunks: {len(documents)} docs → {len(chunks)} chunks")
print(f"\nExample chunk from {chunks[0].metadata['source']}:")
print(f"  {repr(chunks[0].page_content[:200])}")
print(f"  Length: {len(chunks[0].page_content)} chars")
print(f"\nOverlap example (end of chunk 0 vs start of chunk 1):")
print(f"  End of chunk 0: ...{repr(chunks[0].page_content[-50:])}")
print(f"  Start of chunk 1: {repr(chunks[1].page_content[:50])}...")


# ── 4. Embeddings — text as numbers ──────────────────────────────────────────
#
# An embedding converts text to a list of numbers (a vector).
# Similar meanings → similar vectors, even with different words.
# This enables SEMANTIC search: find by meaning, not just keywords.
#
print("\n--- Part 4: Embeddings ---")
# Embed a few example strings to see what they look like
sample_texts = [
    "How many vacation days do employees get?",
    "What is the PTO policy?",  # different words, same meaning
    "How do I track my order?",  # different topic
]

sample_vectors = embeddings.embed_documents(sample_texts)


print(
    f"Embedding dimensions: {len(sample_vectors[0])}"
)  # 1536 for text-embedding-3-small
print(f"First 5 values of text 1: {[round(v, 4) for v in sample_vectors[0][:5]]}")


# Calculate similarity between the vectors (conceptually — FAISS does this for us)
import numpy as np


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


sim_1_2 = cosine_similarity(sample_vectors[0], sample_vectors[1])
sim_1_3 = cosine_similarity(sample_vectors[0], sample_vectors[2])

print(
    f"\nSimilarity between 'vacation days' and 'PTO policy': {sim_1_2:.3f}  ← similar topics"
)
print(
    f"Similarity between 'vacation days' and 'track order':  {sim_1_3:.3f}  ← different topics"
)
print("Higher number = more similar meaning")

# ── 5. Vector store — storing and searching embeddings ───────────────────────
#
# A vector store:
# 1. Takes your chunks, embeds them, and stores the embeddings
# 2. When you search, it embeds the query and finds the closest chunk embeddings
# 3. Returns the matching chunks (Documents)
#
print("\n--- Part 5: Building the vector store ---")

print("Embedding all chunks and building FAISS index...")
vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings,  # used to embed the chunks AND future queries
)
print(f"Vector store built with {vectorstore.index.ntotal} vectors")

# Save it so we don't have to rebuild every time (optional but useful)
vectorstore.save_local("outputs/faiss_index")
print("Saved to outputs/faiss_index/ (can be reloaded later)")

# Basic similarity search
print("\nSearching for: 'vacation days'")
results = vectorstore.similarity_search("How many vacation days do I get?", k=2)
for i, doc in enumerate(results):
    print(f"\n  Result {i + 1} from {doc.metadata['source']}:")
    print(f"  {doc.page_content[:200]}...")


# ── 6. The retriever interface ────────────────────────────────────────────────
#
# A retriever is how you use a vector store in chains.
# It takes a string query and returns a list of Documents.
#
print("\n--- Part 6: Retrievers ---")
# Basic similarity retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},  # return top 3 most similar chunks
)
docs = retriever.invoke("What is the return policy?")
print(f"Retrieved {len(docs)} chunks for 'return policy'")

# MMR retriever — balances relevance with diversity
# Use when you want varied results, not 3 near-identical chunks
mmr_retriever = vectorstore.as_retriever(
    search_type="mmr",  # Maximum Marginal Relevance
    search_kwargs={
        "k": 3,  # return 3 results
        "fetch_k": 10,  # consider 10 candidates first
        "lambda_mult": 0.5,  # 0=max diversity, 1=max relevance
    },
)


# ── 7. Building the complete RAG chain ───────────────────────────────────────
#
# The classic RAG chain:
# 1. User question → retriever finds relevant chunks
# 2. Chunks + question → prompt template
# 3. Model generates answer grounded in the chunks
#
print("\n--- Part 7: The RAG chain ---")


def format_docs(docs):
    """Combine retrieved docs into a single context string."""
    formatted = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown").split("/")[-1]
        formatted.append(f"[Source {i + 1}: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


rag_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful assistant for ACME Corporation.
Answer questions based ONLY on the provided context.
If the answer is not in the context, say "I don't have that information in my knowledge base."
Always mention which source document your answer comes from.
     
Context:
{context}""",
        ),
        ("human", "{question}"),
    ]
)


rag_chain = (
    {
        "context": retriever
        | format_docs,  # question → retrieve docs → format as string
        "question": RunnablePassthrough(),  # question passes through unchanged
    }
    | rag_prompt
    | model
    | StrOutputParser()
)


# Test the RAG chain
questions = [
    "How many vacation days do new employees get?",
    "What's the return window for products?",
    "What are the API rate limits for free tier users?",
    "What is the salary at ACME?",  # not in docs — should say "I don't have that"
]


for q in questions:
    print(f"\nQ: {q}")
    answer = rag_chain.invoke(q)
    print(f"A: {answer}")
    print("-" * 60)


# ── 8. Streaming RAG ─────────────────────────────────────────────────────────
print("\n--- Part 8: Streaming RAG output ---")

print("Q: What are the steps to make a warranty claim?")
print("A: ", end="", flush=True)

for chunk in rag_chain.stream("What are the steps to make a warranty claim?"):
    print(chunk, end="", flush=True)
print()


# ── 9. RAG as a tool for agents ──────────────────────────────────────────────
#
# Give an agent a retrieval tool so it only searches documents when needed.
# The agent can skip retrieval for simple questions ("what is 2+2?")
# and search when genuinely needed ("what does the handbook say about...?")
#
from langchain_core.tools import tool as tool_decorator
from langchain.agents import create_agent


@tool_decorator
def search_company_docs(query: str) -> str:
    """Search ACME company documentation including the employee handbook,
    product FAQ, and technical API docs. Use this when answering questions
    about company policies, products, or APIs. Input should be a specific question."""
    docs = retriever.invoke(query)
    return format_docs(docs)


@tool_decorator
def calculate(expression: str) -> str:
    """Calculate a math expression. Use for arithmetic."""
    try:
        return str(eval(expression))  # noqa
    except Exception as e:
        return f"Error: {e}"


rag_agent = create_agent(
    model=model,
    tools=[search_company_docs, calculate],
    state_modifier=(
        "You are an ACME customer support agent. "
        "Use the search_company_docs tool to answer questions about policies and products. "
        "For simple facts or calculations you know, answer directly without searching."
    ),
)

from langchain_core.messages import HumanMessage as HM

# Test the agent — it should search docs for policy questions
test_questions = [
    "What's 150 * 12?",  # should NOT search docs
    "Does ACME offer bulk discounts? How much?",  # SHOULD search docs
]


for question in test_questions:
    print(f"\nQ: {question}")
    result = rag_agent.invoke({"messages": [HM(content=question)]})
    messages = result["messages"]

    # Find if any tool was called
    used_search = any(
        hasattr(m, "name") and m.name == "search_company_docs" for m in messages
    )
    print(f"Used doc search: {used_search}")
    print(f"A: {messages[-1].content}")
