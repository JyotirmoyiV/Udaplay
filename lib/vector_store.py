"""Part 1: a reusable manager around a persistent ChromaDB collection of games."""
from __future__ import annotations

import json
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings

from .config import CHROMA_PATH, COLLECTION_NAME, get_embedding_function


# Field names differ slightly between datasets, so every record is normalised to these keys.
_ALIASES = {
    "Name": ["name", "title", "gametitle", "game"],
    "Platform": ["platform", "platforms", "console"],
    "YearOfRelease": ["yearofrelease", "year", "releaseyear", "releasedate", "released"],
    "Genre": ["genre", "genres"],
    "Publisher": ["publisher", "publishers"],
    "Description": ["description", "summary", "about"],
}


def normalize_game(raw: dict) -> dict:
    """Map a raw JSON record to the canonical keys (case/spacing-insensitive)."""
    flat = {re.sub(r"[^a-z0-9]", "", str(k).lower()): v for k, v in raw.items()}
    game: dict = {}
    for canonical, aliases in _ALIASES.items():
        value = next((flat[a] for a in aliases if flat.get(a) not in (None, "")), "Unknown")
        game[canonical] = ", ".join(map(str, value)) if isinstance(value, list) else value
    return game


def load_game_files(games_dir: str | Path) -> list[dict]:
    """Read every *.json file in a folder. A file may hold one game or a list of games."""
    games: list[dict] = []
    for path in sorted(Path(games_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        games.extend(normalize_game(g) for g in (data if isinstance(data, list) else [data]))
    return games


def game_to_document(game: dict) -> str:
    """Turn a game record into the text that gets embedded."""
    return (
        f"{game['Name']} [{game['Platform']}] ({game['YearOfRelease']}). "
        f"Genre: {game['Genre']}. Publisher: {game['Publisher']}. {game['Description']}"
    )


def _game_id(game: dict) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", f"{game['Name']}-{game['Platform']}".lower()).strip("-")
    return f"game-{slug}"


class VectorStoreManager:
    """Create, fill and query the `udaplay` collection. Used by both notebooks."""

    def __init__(self, path: str = CHROMA_PATH, collection_name: str = COLLECTION_NAME):
        self.path = path
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=path, settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=get_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def add_games(self, games: list[dict]) -> int:
        """Embed and store games. Uses upsert, so re-running the notebook never duplicates rows."""
        self.collection.upsert(
            ids=[_game_id(g) for g in games],
            documents=[game_to_document(g) for g in games],
            metadatas=[{k: v for k, v in g.items() if v is not None} for g in games],
        )
        return self.count()

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Semantic search. `similarity` is cosine similarity (1.0 = identical)."""
        res = self.collection.query(query_texts=[query], n_results=min(k, max(self.count(), 1)))
        return [
            {
                "name": meta["Name"],
                "platform": meta["Platform"],
                "year": meta["YearOfRelease"],
                "publisher": meta["Publisher"],
                "document": doc,
                "similarity": round(1 - dist, 3),
            }
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def reset(self) -> None:
        """Delete and recreate the collection (use if you change the dataset or embedding model)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            embedding_function=get_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )
