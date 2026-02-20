# LangChain Practice Project
## Zero to Hero — Hands-On Lessons

A progressive set of exercises covering every core LangChain concept.
Each lesson file builds on the last. Run them in order.

---

## Setup with uv (recommended)

### 1. Install uv (if you don't have it)
```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# or via pip
pip install uv
```

### 2. Create and activate the project
```bash
# Clone or create the project folder
cd langchain-practice

# Create a virtual environment with uv
uv venv

# Activate it
source .venv/bin/activate        # macOS/Linux
.venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
uv pip install -r requirements.txt
```

### 4. Set up your API key
```bash
cp .env.example .env
# then open .env and add your OpenAI key
```

---

## Alternative: plain venv (if you prefer)
```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

---

## Lesson Map

| File | Concept | Difficulty |
|------|---------|------------|
| `lessons/01_hello_langchain.py` | Models, Messages, invoke | ⭐ |
| `lessons/02_prompt_templates.py` | ChatPromptTemplate, variables | ⭐ |
| `lessons/03_lcel_chains.py` | Pipe operator, Runnables | ⭐⭐ |
| `lessons/04_structured_output.py` | Pydantic, with_structured_output | ⭐⭐ |
| `lessons/05_tools.py` | @tool decorator, tool calling | ⭐⭐ |
| `lessons/06_agents.py` | create_agent, ReAct loop, streaming | ⭐⭐⭐ |
| `lessons/07_memory.py` | Conversation history, MemorySaver | ⭐⭐⭐ |
| `lessons/08_rag.py` | Documents, embeddings, vector store, RAG chain | ⭐⭐⭐ |

---

## Running a lesson
```bash
python lessons/01_hello_langchain.py
```

Each file is self-contained with comments explaining every line.
Look for `# TODO:` comments — those are your exercises to complete.
