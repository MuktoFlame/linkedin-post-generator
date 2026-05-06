# AI-Powered LinkedIn Post Generator

A multi-agent **LangChain + LangGraph** workflow that classifies a topic and
**conditionally hands it off** to the right writer agent to generate a
polished, multilingual LinkedIn post.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-0.3-1C3C3C?logo=langchain&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-0.6-FF6F00">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.50-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

---

## Table of Contents

1. [Demo](#demo)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Routing Logic](#routing-logic)
5. [Project Structure](#project-structure)
6. [Quickstart](#quickstart)
7. [Detailed Setup](#detailed-setup)
8. [How to Run](#how-to-run)
9. [Programmatic Usage](#programmatic-usage)
10. [Configuration Reference](#configuration-reference)
11. [Security & Data Safety](#security--data-safety)
12. [Troubleshooting](#troubleshooting)
13. [Tech Stack](#tech-stack)
14. [License](#license)

---

## Demo

| Input topic                  | Language | Router decision | Writer used          |
| ---------------------------- | -------- | --------------- | -------------------- |
| `AI in Healthcare`           | English  | `tech`          | Tech Writer Agent    |
| `Remote Work Productivity`   | Bengali  | `general`       | General Writer Agent |

Run `python linkedin_post_generator.py` to reproduce both demos in your terminal,
or launch the Streamlit UI for an interactive experience.

---

## Features

- **Two specialised writer agents**
  - **Tech Writer Agent** — for technology, AI, software, cloud, etc.
  - **General Writer Agent** — for leadership, productivity, lifestyle, etc.
- **Router Agent** powered by an LLM with **structured output** (Pydantic) so
  it always returns a clean `tech` / `general` decision plus a one-line reasoning.
- **Conditional handover** implemented with a real LangGraph **conditional edge** —
  only the relevant writer runs per request.
- **Multilingual** output — English, Bengali, Spanish, Hindi, French, and more.
- **Three ways to use it**: CLI, Jupyter Notebook, or Streamlit Web UI.
- **Provider-flexible** LLM factory: works with **OpenAI** *or* **Groq** (free tier).

---

## Architecture

```
          ┌────────────┐
          │   START    │
          └─────┬──────┘
                ▼
         ┌──────────────┐
         │ Router Agent │   classify_topic
         │tech / general│  (LLM + Pydantic structured output)
         └──────┬───────┘
                │   conditional edge: route_to_writer
        ┌───────┴────────┐
        ▼                ▼
┌──────────────┐  ┌────────────────┐
│ Tech Writer  │  │ General Writer │
│    Agent     │  │     Agent      │
└──────┬───────┘  └────────┬───────┘
       └────────┬──────────┘
                ▼
          ┌───────────┐
          │    END    │
          └───────────┘
```

### How it works, step by step

1. **User input** — `topic` (string) and `language` (string).
2. **Router node (`classify_topic`)** — calls the LLM with a strict system prompt
   and a Pydantic schema (`TopicClassification`). The LLM **must** return:
   - `category` ∈ {`"tech"`, `"general"`}
   - `reasoning` — one short sentence
3. **Conditional edge (`route_to_writer`)** — pure Python function that reads
   `state["category"]` and returns the next node name.
4. **Writer node** — only one of the two writers runs. Each writer is a
   `ChatPromptTemplate | LLM | StrOutputParser` chain whose system prompt
   enforces:
   - 2–4 short paragraphs
   - Professional, engaging tone
   - A thoughtful **question or call-to-action** at the end
   - Output in the user-selected `{language}`
5. **END** — final state contains the post + routing metadata.

---

## Routing Logic

| Topic example                          | Router output | Writer chosen        |
| -------------------------------------- | ------------- | -------------------- |
| AI in Healthcare                       | `tech`        | Tech Writer Agent    |
| Cybersecurity for startups             | `tech`        | Tech Writer Agent    |
| Quantum Computing                      | `tech`        | Tech Writer Agent    |
| Remote Work Productivity               | `general`     | General Writer Agent |
| Leadership Lessons from Football       | `general`     | General Writer Agent |
| Personal Branding on LinkedIn          | `general`     | General Writer Agent |

The router's system prompt explicitly enumerates what counts as **tech**
(software, AI/ML, cybersecurity, cloud, hardware, blockchain, etc.) and
treats everything else as **general** — making the decision deterministic
and easy to audit.

---

## Project Structure

```
.
├── linkedin_post_generator.py     # Core agent (LangGraph workflow)
├── linkedin_post_generator.ipynb  # Jupyter demo notebook
├── app.py                         # Streamlit UI
├── requirements.txt               # Python dependencies
├── .env.example                   # Template for API keys (safe to commit)
├── .gitignore                     # Ignores .env, venv, caches, etc.
└── README.md
```

> The real `.env` file is **never** committed — it is listed in `.gitignore`.

---

## Quickstart

### Prerequisites

- **Python 3.10 or newer**
- A free **Groq API key** (recommended) from <https://console.groq.com/keys>
  *or* an **OpenAI API key** from <https://platform.openai.com/api-keys>
- `git` installed

### One-shot setup (5 commands)

```bash
git clone https://github.com/MuktoFlame/linkedin-post-generator.git
cd linkedin-post-generator
python -m venv .venv
# Activate the venv — see "Detailed Setup" for your OS
pip install -r requirements.txt
cp .env.example .env   # then edit .env and add your API key
python linkedin_post_generator.py
```

You should see two LinkedIn posts printed to the terminal — one in English
(Tech) and one in Bengali (General).

---

## Detailed Setup

### 1. Clone the repository

```bash
git clone https://github.com/MuktoFlame/linkedin-post-generator.git
cd linkedin-post-generator
```

### 2. Create a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (cmd)**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

Copy the example env file and fill in **either** a Groq key (free tier,
recommended) **or** an OpenAI key.

**Windows (PowerShell)**

```powershell
Copy-Item .env.example .env
notepad .env
```

**macOS / Linux**

```bash
cp .env.example .env
${EDITOR:-nano} .env
```

Set the values inside `.env`:

```ini
# Use Groq (free tier — recommended)
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-key-here
GROQ_MODEL=llama-3.3-70b-versatile

# OR use OpenAI
# LLM_PROVIDER=openai
# OPENAI_API_KEY=your-openai-key-here
# OPENAI_MODEL=gpt-4o-mini
```

> **Never commit your `.env` file.** It is already excluded by `.gitignore`.

### 5. Verify the install

```bash
python -c "from linkedin_post_generator import build_graph; build_graph(); print('OK')"
```

If you see `OK`, you're ready to run the demos.

---

## How to Run

You can use the project in three ways. Pick whichever fits you best.

### Option A — Command line (runs both required demos)

```bash
python linkedin_post_generator.py
```

This runs:

- **Demo 1:** `AI in Healthcare` in **English** → routed to the **Tech Writer**
- **Demo 2:** `Remote Work Productivity` in **Bengali** → routed to the **General Writer**

### Option B — Jupyter Notebook

```bash
jupyter notebook linkedin_post_generator.ipynb
```

The notebook walks through:

- Loading environment variables
- Importing the agent
- Visualising the LangGraph workflow as a Mermaid diagram
- Running both required demos
- A bonus cell where you can try your own topic / language

### Option C — Streamlit Web UI

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`), type a topic,
pick a language, and click **Generate**. The UI shows the router decision,
its reasoning, and the final post — and lets you download the post as a
text file.

---

## Programmatic Usage

```python
from linkedin_post_generator import generate_linkedin_post

result = generate_linkedin_post(
    topic="AI in Healthcare",
    language="English",
)

print(result["category"])   # 'tech'
print(result["agent"])      # 'Tech Writer Agent'
print(result["post"])       # the final LinkedIn post
```

The `result` dictionary contains:

| Key         | Description                                                  |
| ----------- | ------------------------------------------------------------ |
| `topic`     | Original topic                                               |
| `language`  | Output language                                              |
| `category`  | `"tech"` or `"general"` from the router                      |
| `reasoning` | One-sentence justification from the router                   |
| `agent`     | Human-readable name of the writer that produced the post     |
| `post`      | Final LinkedIn post text                                     |

---

## Configuration Reference

All configuration is read from environment variables (typically loaded from
`.env`).

| Variable          | Required           | Default                       | Description                                       |
| ----------------- | ------------------ | ----------------------------- | ------------------------------------------------- |
| `LLM_PROVIDER`    | yes                | `groq`                        | `groq` or `openai`                                |
| `GROQ_API_KEY`    | if provider=groq   | —                             | Groq API key (free tier)                          |
| `GROQ_MODEL`      | no                 | `llama-3.3-70b-versatile`     | Any Groq-supported chat model                     |
| `OPENAI_API_KEY`  | if provider=openai | —                             | OpenAI API key                                    |
| `OPENAI_MODEL`    | no                 | `gpt-4o-mini`                 | Any OpenAI chat model                             |


---

## Troubleshooting

| Symptom                                         | Likely cause / fix                                                                                                           |
| ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError: langchain` (or similar)   | Virtual environment not activated, or `pip install -r requirements.txt` not run.                                              |
| `AuthenticationError` / `401` from the LLM      | The API key in `.env` is missing or wrong. Re-check the key and the `LLM_PROVIDER` value.                                    |
| `ValueError: Unknown LLM_PROVIDER='...'`        | `LLM_PROVIDER` must be exactly `groq` or `openai`.                                                                           |
| Streamlit page is blank                         | Make sure you ran `streamlit run app.py` from inside the project folder with the venv activated.                             |
| Notebook can't render the Mermaid graph image   | Harmless — it falls back to ASCII output. Requires internet access to render the PNG.                                        |
| Bengali / non-English output looks garbled      | Your terminal font may not support the script. Try the Streamlit UI or notebook instead.                                     |

---

## Tech Stack

| Layer              | Library                                       |
| ------------------ | --------------------------------------------- |
| LLM Orchestration  | `langchain`, `langchain-core`                 |
| Agent Workflow     | `langgraph` (StateGraph + conditional edges)  |
| LLM Providers      | `langchain-openai`, `langchain-groq`          |
| Structured Output  | `pydantic`                                    |
| Web UI             | `streamlit`                                   |
| Env Management     | `python-dotenv`                               |

---