"""The starter's three tools, served over MCP with section-level search."""

from functools import lru_cache
from typing import Annotated

from mcp.server import MCPServer
from pydantic import Field

from kettle.retrieval import CafeIndex, read_documents

mcp = MCPServer("wandering-kettle")


@lru_cache(maxsize=1)
def index() -> CafeIndex:
    return CafeIndex()


@lru_cache(maxsize=1)
def documents() -> dict[str, str]:
    return {p.source: p.text for p in read_documents("files")}


@mcp.tool()
def search(
    query: Annotated[str, Field(min_length=1, max_length=500)],
    top_k: Annotated[int, Field(ge=1, le=5)] = 3,
) -> list[dict]:
    """Search by meaning. Returns the closest café sections with source and text."""
    return index().search(query, top_k)


@mcp.tool()
def list_documents() -> list[str]:
    """List the exact file names available in the café knowledge base."""
    return list(documents())


@mcp.tool()
def get_document(name: str) -> dict[str, str]:
    """Read a full document by exact filename, often found by a prior search."""
    if name not in documents():
        raise ValueError(f"Unknown café document: {name}")
    return {"source": name, "text": documents()[name]}


if __name__ == "__main__":
    mcp.run()
