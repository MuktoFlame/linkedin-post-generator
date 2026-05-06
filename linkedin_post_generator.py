"""
AI-Powered LinkedIn Post Generator
==================================

A LangChain + LangGraph agentic workflow that:
  1. Accepts a topic and a target language from the user.
  2. Uses a Router Agent to classify the topic as "tech" or "general".
  3. Conditionally hands the request off to either:
       - the Tech Writer Agent, or
       - the General Writer Agent
  4. Produces a polished LinkedIn post (2-4 short paragraphs, professional
     tone, ending with a thoughtful question/CTA) in the chosen language.
"""

from __future__ import annotations

import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv

warnings.filterwarnings(
    "ignore",
    message=r".*allowed_objects.*",
)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from langchain_core.language_models.chat_models import BaseChatModel 
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.prompts import ChatPromptTemplate 
from langgraph.graph import END, START, StateGraph 
from pydantic import BaseModel, Field 

load_dotenv()


# ---------------------------------------------------------------------------
# 1. LLM Factory – supports either OpenAI or Groq (free tier)
# ---------------------------------------------------------------------------
def get_llm(temperature: float = 0.7) -> BaseChatModel:
    """Return a chat LLM based on the LLM_PROVIDER env var.

    - LLM_PROVIDER="openai"  -> uses OPENAI_API_KEY + OPENAI_MODEL
    - LLM_PROVIDER="groq"    -> uses GROQ_API_KEY  + GROQ_MODEL  (free, fast)
    """
    provider = os.getenv("LLM_PROVIDER", "groq").lower()

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=temperature,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY"),
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER='{provider}'. Use 'openai' or 'groq'."
    )


# ---------------------------------------------------------------------------
# 2. Shared graph state
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    """State passed between nodes of the LangGraph workflow."""

    topic: str
    language: str
    category: Literal["tech", "general", ""]
    reasoning: str
    post: str


# ---------------------------------------------------------------------------
# 3. Router Agent – classifies topic as Tech or General
# ---------------------------------------------------------------------------
class TopicClassification(BaseModel):
    """Structured output for the router agent."""

    category: Literal["tech", "general"] = Field(
        description=(
            "'tech' if the topic is primarily about technology, software, "
            "AI/ML, programming, hardware, cybersecurity, data, cloud, "
            "robotics, blockchain, gadgets, IT, etc. Otherwise 'general'."
        )
    )
    reasoning: str = Field(
        description="One short sentence explaining the classification."
    )


ROUTER_SYSTEM_PROMPT = """You are a strict topic classifier for a LinkedIn \
post generator.

Your only job is to decide whether the given topic belongs to the **TECH** \
category or the **GENERAL** category.

TECH topics include (but are not limited to):
- Software, programming languages, frameworks
- Artificial Intelligence, Machine Learning, Data Science, LLMs
- Cybersecurity, networking, cloud computing, DevOps
- Hardware, gadgets, semiconductors, robotics
- Blockchain, Web3, fintech-tech
- IT industry trends, developer productivity tools

GENERAL topics include everything else, e.g.:
- Leadership, management, soft skills
- Marketing, branding, sales (non-tech)
- Career growth, education, mental health
- Remote work culture, productivity habits, entrepreneurship (non-tech)
- Sustainability, finance basics, lifestyle

Be decisive. Return exactly one category."""


def classify_topic(state: AgentState) -> AgentState:
    """Router node: classify the topic using a structured LLM call."""
    llm = get_llm(temperature=0.0).with_structured_output(TopicClassification)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", ROUTER_SYSTEM_PROMPT),
            ("human", "Topic: {topic}\n\nClassify it."),
        ]
    )

    result: TopicClassification = (prompt | llm).invoke({"topic": state["topic"]})

    return {
        **state,
        "category": result.category,
        "reasoning": result.reasoning,
    }


# ---------------------------------------------------------------------------
# 4. Writer Agents
# ---------------------------------------------------------------------------
TECH_WRITER_SYSTEM_PROMPT = """You are a senior **Tech Writer Agent** who \
writes high-performing LinkedIn posts for a professional audience of \
engineers, founders, product leaders and tech executives.

Style guide:
- Tone: confident, knowledgeable, forward-looking, but human and approachable.
- Lead with a hook (a bold statement, surprising stat, or sharp question).
- Use **2 to 4 short paragraphs** separated by a blank line.
- Keep sentences punchy. No fluff. No hashtags inside the paragraphs.
- Sprinkle 1-2 concrete tech specifics (a real concept, tool, trend or stat).
- End with **one thoughtful question or call-to-action** that sparks \
discussion in the comments.
- After the post, add 3-5 relevant hashtags on a single final line.
- Write the entire post in **{language}**.
- Output ONLY the LinkedIn post – no preamble, no explanations, no markdown \
headings."""


GENERAL_WRITER_SYSTEM_PROMPT = """You are a senior **General Writer Agent** \
who writes inspiring LinkedIn posts for a broad professional audience on \
non-technology topics (leadership, career, productivity, mindset, business, \
lifestyle, etc.).

Style guide:
- Tone: warm, authentic, motivating, professional.
- Lead with a hook (a personal-sounding insight or contrarian take).
- Use **2 to 4 short paragraphs** separated by a blank line.
- Prefer storytelling, simple language, and one memorable takeaway.
- No corporate jargon. No hashtags inside the paragraphs.
- End with **one thoughtful question or call-to-action** that invites \
the reader to reply.
- After the post, add 3-5 relevant hashtags on a single final line.
- Write the entire post in **{language}**.
- Output ONLY the LinkedIn post – no preamble, no explanations, no markdown \
headings."""


def _build_writer_chain(system_prompt: str):
    llm = get_llm(temperature=0.8)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                "Write a LinkedIn post about the following topic:\n\n"
                "Topic: {topic}\n"
                "Language: {language}\n",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def tech_writer(state: AgentState) -> AgentState:
    """Tech Writer node."""
    chain = _build_writer_chain(TECH_WRITER_SYSTEM_PROMPT)
    post = chain.invoke({"topic": state["topic"], "language": state["language"]})
    return {**state, "post": post.strip()}


def general_writer(state: AgentState) -> AgentState:
    """General Writer node."""
    chain = _build_writer_chain(GENERAL_WRITER_SYSTEM_PROMPT)
    post = chain.invoke({"topic": state["topic"], "language": state["language"]})
    return {**state, "post": post.strip()}


# ---------------------------------------------------------------------------
# 5. Conditional edge – decides which writer to hand off to
# ---------------------------------------------------------------------------
def route_to_writer(state: AgentState) -> Literal["tech_writer", "general_writer"]:
    """Conditional handover based on the router's classification."""
    return "tech_writer" if state["category"] == "tech" else "general_writer"


# ---------------------------------------------------------------------------
# 6. Build the LangGraph workflow
# ---------------------------------------------------------------------------
def build_graph():
    """Compile the agentic workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("router", classify_topic)
    graph.add_node("tech_writer", tech_writer)
    graph.add_node("general_writer", general_writer)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_to_writer,
        {
            "tech_writer": "tech_writer",
            "general_writer": "general_writer",
        },
    )
    graph.add_edge("tech_writer", END)
    graph.add_edge("general_writer", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# 7. Public API
# ---------------------------------------------------------------------------
def generate_linkedin_post(topic: str, language: str = "English") -> dict:
    """Generate a LinkedIn post end-to-end.

    Parameters
    ----------
    topic : str
        The subject of the post (e.g. "AI in Healthcare").
    language : str
        The output language (e.g. "English", "Bengali", "Spanish").

    Returns
    -------
    dict
        {
            "topic":     <original topic>,
            "language":  <output language>,
            "category":  "tech" | "general",
            "reasoning": "<why the router picked this category>",
            "agent":     "Tech Writer Agent" | "General Writer Agent",
            "post":      "<final LinkedIn post>"
        }
    """
    app = build_graph()
    initial_state: AgentState = {
        "topic": topic,
        "language": language,
        "category": "",
        "reasoning": "",
        "post": "",
    }
    final_state = app.invoke(initial_state)

    return {
        "topic": final_state["topic"],
        "language": final_state["language"],
        "category": final_state["category"],
        "reasoning": final_state["reasoning"],
        "agent": (
            "Tech Writer Agent"
            if final_state["category"] == "tech"
            else "General Writer Agent"
        ),
        "post": final_state["post"],
    }


# ---------------------------------------------------------------------------
# 8. Pretty-printing helper
# ---------------------------------------------------------------------------
def print_result(result: dict) -> None:
    """Nicely format a generation result to stdout."""
    bar = "=" * 70
    print(bar)
    print(f"TOPIC      : {result['topic']}")
    print(f"LANGUAGE   : {result['language']}")
    print(f"CATEGORY   : {result['category'].upper()}  ->  {result['agent']}")
    print(f"REASONING  : {result['reasoning']}")
    print(bar)
    print(result["post"])
    print(bar + "\n")


def save_result_to_file(result: dict, out_dir: str | Path = "outputs") -> Path:
    """Save a generation result as a UTF-8 .txt file.

    Useful when the terminal can't render non-Latin scripts (e.g. Bengali on
    classic Windows PowerShell). The saved file always renders correctly in
    VS Code, Notepad, or any modern editor.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_topic = "".join(
        c if c.isalnum() else "_" for c in result["topic"]
    ).strip("_")[:40]
    filename = f"{timestamp}_{result['category']}_{safe_topic}.txt"
    file_path = out_path / filename

    bar = "=" * 70
    content = (
        f"{bar}\n"
        f"TOPIC      : {result['topic']}\n"
        f"LANGUAGE   : {result['language']}\n"
        f"CATEGORY   : {result['category'].upper()}  ->  {result['agent']}\n"
        f"REASONING  : {result['reasoning']}\n"
        f"{bar}\n"
        f"{result['post']}\n"
        f"{bar}\n"
    )
    file_path.write_text(content, encoding="utf-8")
    return file_path


# ---------------------------------------------------------------------------
# 9. CLI entry-point – runs the two required demos
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demos = [
        {"topic": "AI in Healthcare", "language": "English"},
        {"topic": "Remote Work Productivity", "language": "Bengali"},
    ]

    for demo in demos:
        result = generate_linkedin_post(**demo)
        print_result(result)
        saved_path = save_result_to_file(result)
        print(f"[saved] {saved_path}\n")
