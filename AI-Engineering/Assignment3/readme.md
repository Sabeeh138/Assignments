# The Wandering Kettle

A local café knowledge assistant for AI Engineering Assignment 03. It compares two
ChromaDB indexes, exposes the starter's retrieval tools over MCP, and runs either
one-shot RAG or a bounded ReAct loop.

## Setup

Use Python 3.11 or newer. These commands are for PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `.venv/bin/python` in place of the Windows path. E5
downloads on the first retrieval run. Set `KETTLE_EMBED_MODEL` to an existing
local copy of `intfloat/multilingual-e5-small` to work offline.

For the LLM commands, install and start [Ollama](https://ollama.com/download).
Pull the starter's default model with `ollama pull qwen3:1.7b`. The assistant
defaults to `http://127.0.0.1:11434/v1`. Retrieval and MCP work without Ollama.

The recorded demo uses Qwen2.5-1.5B-Instruct (Q4_K_M) through llama.cpp. To
reproduce that setup, use [llama.cpp](https://github.com/ggml-org/llama.cpp/releases)
and the [Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF).
Start the comparison model in one terminal and run the assistant in another.

```powershell
llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf --alias qwen2.5-1.5b --host 127.0.0.1 --port 18170 --ctx-size 8192 --jinja
$env:KETTLE_CHAT_URL = 'http://127.0.0.1:18170/v1'
$env:KETTLE_MODEL = 'qwen2.5-1.5b'
```

## Run the assignment

| Part | Command after `python -m kettle` | What it shows |
|---|---|---|
| A | `retrieve --json evidence/retrieval.json` | Five comparisons at equal top K, with IDs, distances, text and relevance judgments |
| B | `raw --json evidence/raw-mcp.json` | JSON-RPC initialization, discovery and invocation |
| B | `mcp --json evidence/sdk-mcp.json` | SDK client, negotiated version, tools and search result |
| C | `rag --json evidence/rag.json` | Five café topics and an out-of-corpus question, with at most one tool call each |
| D | `react --json evidence/react.json` | Cat challenge, a short stopping case, and public action and observation traces |

Supply one or more quoted questions to `rag` or `react` to replace the built-in
cases. The optional `--json` path saves the full output. To run the agent
regression tests, use `python -m unittest discover -s tests -v`.

## Design and attribution

`retrieval.py` indexes the seven UTF-8 source files using multilingual E5 vectors
and cosine distance. Its improved index groups paragraphs by section and returns
the source filename and section. ChromaDB rebuilds the small in-memory index
at process startup or on first server search.

`server.py` provides the starter's `search`, `list_documents`, and
`get_document` tools. `client.py` starts the local stdio server and reads its
tool schemas. `assistant.py` converts those schemas into a decision prompt and
lets the host check and execute requests. One-shot mode allows one tool call.
ReAct can use multiple observations before answering. Each run keeps its own
history, checks arguments and evidence IDs, and has a six-decision cap.
The built-in cat challenge gives the model three lookup topics and source hints
from the corpus so the small demo model checks each part. The model still
selects the tool, builds its arguments, and writes the final answer.
The host marks the pet-cat policy as unresolved if the observation contains no
explicit reference to cats. It then asks the model to summarize the verified
menu and allergy excerpts. When both source checks succeed, the displayed
answer pairs the policy gap with exact menu and allergen excerpts.
The report records the separate gift-card RAG test and explains the unsupported
answer observed there.

The seven fictional café documents and the baseline pipeline come from
[MCP RAG from scratch](https://github.com/t-ishii66/mcp-rag-from-scratch/tree/8d5093bef59ebc7049aef1338f01428a0ecd546e),
by t-ishii66. Its `steps/01_chromadb.py` through `steps/04_rag.py` are the
reference walkthrough. This repository contains the assignment implementation
and the café data used to reproduce its results.

See the [four-page report](output/pdf/assignment-03-report.pdf) and the
[narrated terminal demo](output/assignment-03-demo.mp4).
