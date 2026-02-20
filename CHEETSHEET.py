# LangChain Quick Reference — Cheat Sheet
# Keep this file open while working through lessons

# ── SETUP ──────────────────────────────────────────────────────────────────────

# Install
# uv venv && source .venv/bin/activate
# uv pip install -r requirements.txt

# Import pattern
from dotenv import load_dotenv

load_dotenv()  # ALWAYS first


# ── MODELS ────────────────────────────────────────────────────────────────────

from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
# temperature: 0=deterministic, 0.7=creative, 1.0=random

# Models auto-read OPENAI_API_KEY from environment


# ── MESSAGES ──────────────────────────────────────────────────────────────────

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

# SystemMessage  → AI behavior/persona
# HumanMessage   → user input
# AIMessage      → AI response (returned by model.invoke())
# ToolMessage    → result of a tool execution

response = model.invoke(
    [
        SystemMessage(content="Be concise."),
        HumanMessage(content="Your question here"),
    ]
)
print(response.content)  # the text
print(response.usage_metadata)  # token counts


# ── PROMPT TEMPLATES ──────────────────────────────────────────────────────────

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a {persona}."),
        MessagesPlaceholder("history"),  # slot for list of messages
        ("human", "{question}"),
    ]
)

# Fill and use
messages = prompt.format_messages(
    persona="helpful assistant",
    history=[...],
    question="Hello",
)


# ── LCEL CHAINS ───────────────────────────────────────────────────────────────

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
)

chain = prompt | model | StrOutputParser()

chain.invoke({"persona": "chef", "history": [], "question": "hi"})
chain.stream({"persona": "chef", "history": [], "question": "hi"})  # yields chunks
chain.batch([{"persona": "chef", ...}, {...}])                      # parallel

# Pass-through original input
parallel = RunnableParallel(
    {
        "original": RunnablePassthrough(),
        "result": chain,
    }
)

# Wrap any function
chain = chain | RunnableLambda(lambda text: text.upper())

# Add fields to input dict
enriched = RunnablePassthrough.assign(word_count=lambda x: len(x["text"].split()))


# ── STRUCTURED OUTPUT ─────────────────────────────────────────────────────────

from pydantic import BaseModel, Field
from typing import Optional, Literal


class MyModel(BaseModel):
    name: str = Field(description="The name")
    score: float = Field(description="Score 0-10", ge=0, le=10)
    status: Literal["active", "inactive"] = Field(description="Current status")
    notes: Optional[str] = Field(default=None, description="Optional notes")


structured = model.with_structured_output(MyModel)
result = structured.invoke("Analyze something")
print(result.name)  # typed, validated Python object


# ── TOOLS ─────────────────────────────────────────────────────────────────────

from langchain_core.tools import tool


@tool
def my_tool(city: str, metric: str = "temperature") -> str:
    """Get weather data for a city. Use when asked about weather.   ← AI reads this
    Specify metric: 'temperature', 'humidity', or 'conditions'."""
    return f"Weather data for {city}: simulated result"


# Name, description, and type hints all matter — the AI uses all three

# Bind to model
model_with_tools = model.bind_tools([my_tool])
response = model_with_tools.invoke([HumanMessage(content="Weather in Tokyo?")])
# response.tool_calls → list of {name, args, id}

# Execute tool and pass result back
messages = [HumanMessage(content="Weather in Tokyo?")]
response = model_with_tools.invoke(messages)
for tc in response.tool_calls:
    result = my_tool.invoke(tc["args"])
    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
final = model_with_tools.invoke(messages)


# ── AGENTS ────────────────────────────────────────────────────────────────────

from langgraph.prebuilt import create_react_agent

agent = create_react_agent(
    model=model,
    tools=[my_tool],
    state_modifier="You are a helpful assistant.",  # system prompt
)

result = agent.invoke({"messages": [HumanMessage(content="Question")]})
print(result["messages"][-1].content)  # final answer

# Streaming
for chunk in agent.stream({"messages": [HumanMessage(content="Question")]}):
    if "agent" in chunk and chunk["agent"]["messages"][0].content:
        print(chunk["agent"]["messages"][0].content)


# ── MEMORY ────────────────────────────────────────────────────────────────────

from langchain_core.messages import trim_messages
from langgraph.checkpoint.memory import MemorySaver

# For simple chatbots: maintain a list
history = []
history.append(HumanMessage(content="Hi"))
response = model.invoke([SystemMessage(content="Be helpful")] + history)
history.append(response)

# Trim if getting too long
trimmed = trim_messages(
    history,
    max_tokens=3000,
    strategy="last",
    token_counter=model,
    allow_partial=False,
    start_on="human",
)

# For agents: MemorySaver with thread_id
memory = MemorySaver()
agent = create_react_agent(model=model, tools=[], checkpointer=memory)
config = {"configurable": {"thread_id": "user_123"}}  # one per user/session
agent.invoke({"messages": [HumanMessage(content="Hi")]}, config=config)


# ── RAG PIPELINE ──────────────────────────────────────────────────────────────

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader,
    WebBaseLoader,
)

# 1. Load
docs = DirectoryLoader("data/", glob="*.txt", loader_cls=TextLoader).load()

# 2. Split
chunks = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200
).split_documents(docs)

# 3. Embed + store
vectorstore = FAISS.from_documents(
    chunks, OpenAIEmbeddings(model="text-embedding-3-small")
)
vectorstore.save_local("faiss_index")  # save
vectorstore = FAISS.load_local("faiss_index", embeddings)  # reload

# 4. Retrieve
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 4})

# 5. RAG chain
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | ChatPromptTemplate.from_messages(
        [
            ("system", "Answer from context:\n{context}"),
            ("human", "{question}"),
        ]
    )
    | model
    | StrOutputParser()
)
answer = rag_chain.invoke("Your question")


# ── COMMON IMPORT MAP ─────────────────────────────────────────────────────────

# Models
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama

# Core abstractions
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
)
from langchain_core.tools import tool
from langchain_core.documents import Document

# Agents
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# Document handling
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, WebBaseLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS, Chroma
