# UdaPlay – a video-game research agent

UdaPlay answers natural-language questions about video games using a **two-tier retrieval strategy**:

1. **Retrieve** from a local ChromaDB vector database of 15 games (RAG)
2. **Evaluate** whether the retrieved documents really answer the question (LLM judge, confidence 0–1)
3. **Search the web** with Tavily only when the internal result is not good enough
4. **Answer** with a confidence level and cited sources (dataset entry or URL)
5. **Remember** web findings in persistent long-term memory (stand-out feature)

The agent is a **state machine** with **session memory** (follow-ups such as *"Who published it?"* work) and **long-term memory** (a later session can reuse an earlier web finding without searching again).

```
REWRITE_QUERY ─► RETRIEVE ─► EVALUATE ─┬─► ANSWER ─► REMEMBER ─► DONE
                (dataset + memory)     └─► WEB_SEARCH ─► ANSWER
```

## Project structure

| Path | Purpose |
|---|---|
| `Udaplay_01_starter_project.ipynb` | Part 1 – load `games/*.json`, embed, store in persistent ChromaDB, semantic search |
| `Udaplay_02_starter_project.ipynb` | Part 2 – tools, state-machine agent, example queries and report |
| `lib/vector_store.py` | `VectorStoreManager`: reusable ChromaDB wrapper (collection `udaplay` in `chromadb/`) |
| `lib/tools.py` | The three tools: `retrieve_game`, `evaluate_retrieval`, `game_web_search` |
| `lib/workflow.py` | Small state-machine abstraction |
| `lib/long_term_memory.py` | Persistent memory of web findings (collection `udaplay_memory`, 14-day expiry) |
| `lib/agent.py` | `UdaPlayAgent` (states, session memory, audit trail) |
| `lib/reporting.py` | Cited markdown report, JSON output, summary table |
| `lib/config.py` | Environment loading, model settings, OpenAI helpers |
| `games/` | One JSON file per game (15 games) |

## Setup

Python 3.11+ is required.

```bash
pip install -r requirements.txt
cp .env.example .env     # then fill in your own keys
```

`.env` needs `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `TAVILY_API_KEY`
(free Tavily key: https://app.tavily.com/home). The `.env` file is git-ignored.

## Run

Run both notebooks from this folder, **in order**:

1. `Udaplay_01_starter_project.ipynb` builds the `chromadb/` folder (collection `udaplay`)
2. `Udaplay_02_starter_project.ipynb` loads that same database and runs the agent

If Part 2 reports an empty or missing collection, re-run Part 1 from this folder.

Optional environment variables: `UDAPLAY_CHAT_MODEL` (default `gpt-4o-mini`) and `UDAPLAY_EMBED_MODEL`.

## Example queries (Part 2)

| Query | Expected path |
|---|---|
| When was Pokémon Gold and Silver released? | local dataset only |
| Which one was the first 3D platformer Mario game? | local dataset only |
| Was Mortal Kombat X released for PlayStation 5? | dataset → evaluate → **web search** |
| Who published it, and which console was it launched on? | follow-up resolved from session memory |
| What is Rockstar Games working on right now? | dataset → evaluate → **web search** |
| Mortal Kombat X question again, in a new session | answered from **long-term memory**, no web search, original URL cited |

Answers can vary between runs because LLM output and web results change.

## Design notes

- Vector search always returns *something*, so a separate evaluation step decides whether the hit truly answers the question; this is what triggers the web fallback.
- Citations are restricted in code to sources the agent was actually given (dataset entries or search-result URLs), so a hallucinated source is dropped.
- Only cited, non-low-confidence web answers are saved, and saved entries expire after 14 days (`UDAPLAY_MEMORY_TTL_DAYS`) so time-sensitive answers don't go stale. Part 2 clears memory at the start so the web-fallback demo is reproducible.
- A failed web search does not crash the session; the agent answers with low confidence instead.
