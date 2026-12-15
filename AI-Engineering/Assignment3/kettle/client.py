"""MCP client shared by the direct demo, one-shot RAG, and the agent."""

import json
import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def connect():
    config = ("KETTLE_EMBED_MODEL", "HF_HOME", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_XET", "HF_HUB_DISABLE_PROGRESS_BARS",
              "OMP_NUM_THREADS", "TQDM_DISABLE", "TOKENIZERS_PARALLELISM")
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "kettle.server"],
        env={name: os.environ[name] for name in config if name in os.environ},
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as client:
            handshake = await client.initialize()
            yield client, handshake


def payload(result):
    """Unwrap SDK structured output, accepting the text form for interoperability."""
    if result.is_error:
        raise ValueError(" ".join(block.text for block in result.content if block.type == "text"))
    if result.structured_content is not None:
        data = result.structured_content
        return data["result"] if set(data) == {"result"} else data
    text = "\n".join(block.text for block in result.content if block.type == "text")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text
