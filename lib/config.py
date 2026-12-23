"""Environment, model settings and OpenAI helpers shared by Part 1 and Part 2."""
from __future__ import annotations

import json
import os
from functools import lru_cache

from chromadb.utils import embedding_functions
from dotenv import find_dotenv, load_dotenv
from openai import OpenAI
from pydantic import BaseModel

# find_dotenv() finds the .env file in this folder (or a parent folder);
# override=True makes the values in .env win over anything already set.
load_dotenv(find_dotenv(), override=True)

CHAT_MODEL = os.getenv("UDAPLAY_CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("UDAPLAY_EMBED_MODEL")  # optional; default is Chroma's OpenAI default

# These two values must be identical in Part 1 and Part 2.
CHROMA_PATH = "chromadb"
COLLECTION_NAME = "udaplay"

CONFIDENCE_THRESHOLD = 0.7  # below this the agent falls back to web search

# Long-term memory of web findings (second collection in the same chromadb/ folder)
MEMORY_COLLECTION = "udaplay_memory"
MEMORY_TTL_DAYS = float(os.getenv("UDAPLAY_MEMORY_TTL_DAYS", "14"))


def check_env() -> None:
    assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY is not set"
    assert os.getenv("OPENAI_BASE_URL"), "OPENAI_BASE_URL is not set"
    assert os.getenv("TAVILY_API_KEY"), "TAVILY_API_KEY is not set"


def get_embedding_function():
    """Same embedding function for creating (Part 1) and loading (Part 2) the collection."""
    kwargs = {"api_key_env_var": "OPENAI_API_KEY", "api_base": os.getenv("OPENAI_BASE_URL")}
    if EMBED_MODEL:
        kwargs["model_name"] = EMBED_MODEL
    return embedding_functions.OpenAIEmbeddingFunction(**kwargs)


@lru_cache(maxsize=1)
def get_llm() -> OpenAI:
    return OpenAI()  # reads OPENAI_API_KEY and OPENAI_BASE_URL from the environment


def chat(system: str, user: str) -> str:
    resp = get_llm().chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content.strip()


def chat_json(system: str, user: str, schema: type[BaseModel]) -> BaseModel:
    """JSON-mode call validated with Pydantic (works on any OpenAI-compatible endpoint)."""
    full_system = (
        f"{system}\n\nReply with ONE JSON object matching this JSON Schema, and nothing else:\n"
        f"{json.dumps(schema.model_json_schema())}"
    )
    resp = get_llm().chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": full_system}, {"role": "user", "content": user}],
    )
    return schema.model_validate_json(resp.choices[0].message.content)
