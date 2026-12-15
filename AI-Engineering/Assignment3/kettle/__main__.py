"""Run the four assignment demonstrations from the repository root."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from kettle.assistant import ChatModel, Topic, answer
from kettle.client import connect, payload

CHALLENGE = (
    "I'm planning to visit the café with my cat. Can I sit outside, what food options "
    "are available, and are there any allergy considerations I should know about?"
)
CHALLENGE_TOPICS = (
    Topic("Outdoor terrace policy for pet cats. The pet and assistance-animal rules are in faq.txt.",
          ("cat", "cats", "feline", "felines"),
          "The retrieved policy does not confirm whether pet cats are allowed on the terrace."),
    Topic(
        "Food options on the menu, including meals and sandwiches. See menu_food.txt.",
        excerpt_source="menu_food.txt",
        excerpt_patterns=(r"^Roasted vegetable and hummus - \$[\d.]+$",
                          r"^Rice porridge with pickled plum - \$[\d.]+$",
                          r"^Mushroom toast with thyme - \$[\d.]+$"),
        excerpt_label="Example menu items include ",
    ),
    Topic(
        "Allergy and cross-contact considerations, including shared surfaces. See allergens.txt.",
        excerpt_source="allergens.txt",
        excerpt_patterns=(r"Almond croissants are made[\s\S]*?free of traces\.",
                          r"Everything is handled[\s\S]*?things listed above\."),
        excerpt_label="Allergy considerations. ",
    ),
)
RAG_QUESTIONS = [
    "What time do you close on Sunday?",
    "How much is a flat white?",
    "Can I bring my dog to the café?",
    "Where can I find the Wi-Fi password?",
    "What plant-based food options are available?",
    "Do you sell electronic gift cards?",
]
RETRIEVAL_CASES = [
    ("Where can I find the wireless internet password?", "faq.txt", "IS THERE WIRELESS INTERNET?"),
    ("What time do you close on Sunday?", "hours_access.txt", "WHEN WE ARE OPEN"),
    ("How much is a flat white?", "menu_drinks.txt", "ESPRESSO BAR"),
    ("Are almond pastries handled separately?", "allergens.txt", "NUTS"),
    ("¿Puedo llevar a mi perro a la cafetería?", "faq.txt", "ANIMALS"),
]


def compare(top_k: int) -> dict:
    from kettle.retrieval import CafeIndex

    index = CafeIndex(("files", "sections"))
    rows = []
    for question, source, section in RETRIEVAL_CASES:
        row = {"question": question, "expected_source": source, "expected_section": section}
        for mode in ("files", "sections"):
            hits = index.search(question, top_k, mode)
            row[mode] = {
                "hits": hits,
                "relevant_top_1": hits[0]["source"] == source
                and (mode == "files" or hits[0]["section"] == section),
                "characters": sum(len(hit["text"]) for hit in hits),
            }
        rows.append(row)
    return {"top_k": top_k, "counts": {m: c.count() for m, c in index.collections.items()},
            "cases": rows}


def raw_mcp() -> list[dict]:
    """Send newline-framed JSON-RPC directly to the same SDK server."""
    requests = [
        {"id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "kettle-raw-client", "version": "1.0"},
        }},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call",
         "params": {"name": "search", "arguments": {"query": "dog on terrace", "top_k": 1}}},
    ]
    with subprocess.Popen(
        [sys.executable, "-m", "kettle.server"], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, text=True, encoding="utf-8",
    ) as process:
        exchanges = []
        for request in requests:
            request = {"jsonrpc": "2.0", **request}
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            response = json.loads(process.stdout.readline()) if "id" in request else None
            if response and (response.get("id") != request["id"] or "error" in response):
                raise RuntimeError(f"MCP request failed: {response}")
            exchanges.append({"request": request, "response": response})
        process.stdin.close()
        process.wait(timeout=15)
    return exchanges


async def use_mcp(args):
    async with connect() as (client, handshake):
        tools = (await client.list_tools()).tools
        if args.command == "mcp":
            arguments = {"query": "dog on terrace", "top_k": 1}
            result = payload(await client.call_tool("search", arguments))
            return {"protocol": handshake.protocol_version, "server": handshake.server_info.name,
                    "tools": [tool.name for tool in tools], "tool": "search",
                    "arguments": arguments, "result": result}
        questions = args.question or (RAG_QUESTIONS if args.command == "rag"
                                      else [CHALLENGE, RAG_QUESTIONS[1]])
        model = ChatModel()
        runs = []
        for question in questions:
            topics = CHALLENGE_TOPICS if question == CHALLENGE else ()
            run = await answer(client, tools, model, question, args.command, topics=topics)
            runs.append({"question": question, **asdict(run)})
        return {"model": model.model, "mode": args.command, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("retrieve", "raw", "mcp", "rag", "react"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--json", type=Path, help="also write the full trace to this file")
        if command == "retrieve":
            subparser.add_argument("--top-k", type=int, choices=range(1, 6), default=3)
        if command in ("rag", "react"):
            subparser.add_argument("question", nargs="*", help="quote each full question")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    if args.command == "retrieve":
        result = compare(args.top_k)
    elif args.command == "raw":
        result = raw_mcp()
    else:
        result = asyncio.run(use_mcp(args))
    output = json.dumps(result, indent=2, ensure_ascii=True)
    print(output)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(output + "\n", encoding="utf-8")
    if isinstance(result, dict) and any(
        run["status"] != "answered" for run in result.get("runs", [])
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
