"""Part 2: the three agent tools, plus a small registry so every call is traceable."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Literal

from pydantic import BaseModel, Field
from tavily import TavilyClient

from .config import chat_json
from .long_term_memory import LongTermMemory
from .vector_store import VectorStoreManager


# ----------------------------- structured outputs ----------------------------- #
class RetrievalEvaluation(BaseModel):
    sufficient: bool = Field(description="True only if the documents directly answer the question")
    confidence: float = Field(ge=0, le=1, description="0-1 confidence that the documents answer it")
    reasoning: str = Field(description="One or two sentences explaining the judgement")


class GameAnswer(BaseModel):
    answer: str = Field(description="Clear, natural-language answer to the user's question")
    confidence: Literal["high", "medium", "low"]
    sources: list[str] = Field(description="Sources actually used, chosen from the allowed list")
    used_web_search: bool = False
    used_memory: bool = False


# ----------------------------------- tools ----------------------------------- #
def retrieve_game(kb: VectorStoreManager, query: str, k: int = 3) -> list[dict]:
    """Tool 1: semantic search over the local games vector database."""
    return kb.search(query, k=k)


def evaluate_retrieval(query: str, documents: list[dict]) -> RetrievalEvaluation:
    """Tool 2: LLM-as-judge that rates whether the retrieved documents can answer the query."""
    docs = "\n".join(f"- (similarity {d['similarity']}) {d['document']}" for d in documents) or "(none)"
    return chat_json(
        "You judge whether retrieved documents from a static dataset of 15 classic video games "
        "can answer a question. Vector search always returns *something*, so check that the "
        "documents truly contain the requested fact about the requested game. Questions about "
        "current or recent events ('right now', 'latest', 'upcoming'), companies' ongoing "
        "projects, or games or platforms not covered by the documents are NOT answerable: "
        "mark sufficient=false. Documents starting with '[Learned from an earlier web search on "
        "DATE]' are findings the system saved from the web; they count as valid evidence if they "
        "directly answer the question and are recent enough for it. Be strict: if the "
        "question asks for several facts (for example a publisher AND a platform), every "
        "one of them must be explicitly stated in the documents; if any part is missing "
        "or only guessed, mark sufficient=false and give a confidence of at most 0.5. "
        "Never fill gaps with outside knowledge.",
        f"Question: {query}\n\nRetrieved documents:\n{docs}",
        RetrievalEvaluation,
    )


def game_web_search(query: str, max_results: int = 4) -> list[dict]:
    """Tool 3: web search through the Tavily API (the fallback tier)."""
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    res = client.search(query=query, max_results=max_results, search_depth="advanced",
                         exclude_domains=["facebook.com", "instagram.com", "youtube.com", "tiktok.com", "pinterest.com"])
    return [
        {"title": r["title"], "url": r["url"], "content": r["content"]}
        for r in res.get("results", [])
    ]


# --------------------------------- registry ---------------------------------- #
@dataclass
class Tool:
    name: str
    description: str
    func: Callable


def build_toolbox(kb: VectorStoreManager, memory: LongTermMemory | None = None) -> dict[str, Tool]:
    tools = {
        "retrieve_game": Tool(
            "retrieve_game",
            "Search the local vector database of 15 games (semantic search).",
            lambda query, k=3: retrieve_game(kb, query, k),
        ),
        "evaluate_retrieval": Tool(
            "evaluate_retrieval",
            "Judge whether the retrieved documents answer the question; returns confidence 0-1.",
            evaluate_retrieval,
        ),
        "game_web_search": Tool(
            "game_web_search",
            "Search the web with Tavily when the local dataset is not enough.",
            game_web_search,
        ),
    }
    if memory is not None:  # extra tool (stand-out): recall what earlier sessions learned
        tools["recall_memory"] = Tool(
            "recall_memory",
            "Search long-term memory of answers learned from earlier web searches.",
            lambda query, k=2: memory.recall(query, k),
        )
    return tools
