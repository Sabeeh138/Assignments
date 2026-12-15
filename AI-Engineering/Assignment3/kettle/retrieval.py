"""Compare the starter's whole-file index with a section-level Chroma index."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

DOCUMENTS = Path(__file__).resolve().parent.parent / "data" / "documents"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class Passage:
    source: str
    section: str
    text: str

    @property
    def id(self) -> str:
        return f"{self.source}#{self.section}"


def read_documents(mode: str) -> list[Passage]:
    passages = []
    for path in sorted(DOCUMENTS.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if mode == "files":
            passages.append(Passage(path.name, "FULL DOCUMENT", text))
            continue
        title, *blocks = re.split(r"\n\s*\n", text)
        section = "INTRODUCTION"
        paragraphs = []
        for block in blocks:
            if re.fullmatch(r"[A-Z][A-Z ?'&/()-]+", block):
                if paragraphs:
                    body = "\n\n".join(paragraphs)
                    passages.append(Passage(path.name, section, f"{title}\n{section}\n\n{body}"))
                section = block
                paragraphs = []
            else:
                paragraphs.append(block)
        if paragraphs:
            body = "\n\n".join(paragraphs)
            passages.append(Passage(path.name, section, f"{title}\n{section}\n\n{body}"))
    if not passages:
        raise FileNotFoundError(f"No café sources found in {DOCUMENTS}")
    return passages


class CafeIndex:
    def __init__(self, modes: tuple[str, ...] = ("sections",)):
        self.documents = {p.source: p.text for p in read_documents("files")}
        self.embed = SentenceTransformerEmbeddingFunction(
            model_name=os.getenv("KETTLE_EMBED_MODEL", EMBEDDING_MODEL),
            device="cpu", normalize_embeddings=True,
        )
        self.client = chromadb.EphemeralClient()
        self.collections = {}
        for mode in modes:
            passages = read_documents(mode)
            collection = self.client.get_or_create_collection(
                f"kettle_{mode}", embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
            )
            collection.upsert(
                ids=[p.id for p in passages],
                documents=[p.text for p in passages],
                embeddings=self.embed(["passage: " + p.text for p in passages]),
                metadatas=[{"source": p.source, "section": p.section} for p in passages],
            )
            self.collections[mode] = collection

    def search(self, query: str, top_k: int = 3, mode: str = "sections") -> list[dict]:
        if not query.strip() or not 1 <= top_k <= 5:
            raise ValueError("Supply a non-blank query and top_k between 1 and 5.")
        collection = self.collections[mode]
        result = collection.query(
            query_embeddings=self.embed(["query: " + query]),
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"id": identifier, **metadata, "distance": round(distance, 4), "text": text}
            for identifier, metadata, distance, text in zip(
                result["ids"][0], result["metadatas"][0],
                result["distances"][0], result["documents"][0], strict=True,
            )
        ]
