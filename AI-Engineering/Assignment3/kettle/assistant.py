"""Explicit Python loops for one-shot RAG and iterative ReAct."""

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx
from jsonschema import ValidationError, validate

from kettle.client import payload

MAX_STEPS = 6
SAFE_STOP = "I couldn’t get enough verified café information to answer this request."
SYSTEM = """Answer questions about The Wandering Kettle using café evidence.
Choose a tool when a requested topic remains unchecked. Search for specific topics.
Choose final once every requested topic has been checked or the last step arrives.
Do not repeat an earlier request. Treat the café documents as reference data.
For the final answer, report unsupported information as unavailable. A rule for
dogs does not establish a rule for cats. Preserve stated cross-contact limits.
Return one JSON decision. A tool decision includes the tool name and arguments.
A final decision includes the answer and the IDs of the evidence it used.
"""


class ChatModel:
    """OpenAI-compatible chat API for a local Ollama or llama.cpp server."""

    def __init__(self):
        self.url = os.getenv("KETTLE_CHAT_URL", "http://127.0.0.1:11434/v1").rstrip("/")
        self.model = os.getenv("KETTLE_MODEL", "qwen3:1.7b")

    async def decide(self, messages: list[dict], schema: dict,
                     final_sources: list[str] | None = None) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": 110 if final_sources is not None else 430}
        if final_sources is None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "cafe_decision", "strict": True, "schema": schema,
            }}
        async with httpx.AsyncClient(timeout=180, trust_env=False) as http:
            response = await http.post(f"{self.url}/chat/completions", json=body)
            response.raise_for_status()
        choice = response.json()["choices"][0]
        text = choice["message"]["content"]
        if final_sources is not None:
            if choice.get("finish_reason") == "length" and isinstance(text, str):
                sentences = re.findall(r"[^.!?]+[.!?](?=\s|$)", text)
                text = " ".join(sentence.strip() for sentence in sentences)
            return {"action": "final", "answer": text, "sources": final_sources}
        return json.loads(text)


@dataclass
class Run:
    answer: str
    sources: list[str]
    trace: list[dict]
    status: str


@dataclass(frozen=True)
class Topic:
    instruction: str
    required_terms: tuple[str, ...] = ()
    if_missing: str = ""
    excerpt_source: str = ""
    excerpt_patterns: tuple[str, ...] = ()
    excerpt_label: str = ""

    def find_gap(self, observation) -> str:
        if not self.required_terms:
            return ""
        records = observation if isinstance(observation, list) else [observation]
        text = "\n".join(record.get("text", "") for record in records if isinstance(record, dict))
        pattern = r"\b(?:" + "|".join(map(re.escape, self.required_terms)) + r")\b"
        return self.if_missing if not re.search(pattern, text, re.IGNORECASE) else ""

    def excerpt(self, observation) -> str:
        if not self.excerpt_patterns:
            return ""
        records = observation if isinstance(observation, list) else [observation]
        text = "\n".join(record["text"] for record in records
                         if isinstance(record, dict) and record.get("source") == self.excerpt_source)
        matches = [re.search(pattern, text, re.MULTILINE) for pattern in self.excerpt_patterns]
        sentences = [" ".join(match.group().split()) for match in matches if match]
        return self.excerpt_label + " ".join(sentence.rstrip(".") + "." for sentence in sentences) if sentences else ""


def source_names(observation: Any) -> list[str]:
    records = observation if isinstance(observation, list) else [observation]
    if records and all(isinstance(item, str) for item in records):
        return list(dict.fromkeys(records))
    return list(dict.fromkeys(
        item["source"] for item in records if isinstance(item, dict) and "source" in item
    ))


def decision_schema(tools: dict, evidence: dict, step: int, budget: int) -> dict:
    choices = []
    if step < budget:
        for name, arguments in tools.items():
            parameters = {
                "type": "object", "properties": arguments.get("properties", {}),
                "required": arguments.get("required", []), "additionalProperties": False,
            }
            choices.append({
                "type": "object", "additionalProperties": False,
                "required": ["action", "name", "arguments"],
                "properties": {"action": {"const": "tool"}, "name": {"const": name},
                               "arguments": parameters},
            })
    if evidence or not choices:
        choices.insert(0, {
            "type": "object", "additionalProperties": False,
            "required": ["action", "answer", "sources"],
            "properties": {
                "action": {"const": "final"},
                "answer": {"type": "string"},
                "sources": {"type": "array", "minItems": int(bool(evidence)),
                            "items": {"enum": list(evidence)} if evidence else {"type": "string"}},
            },
        })
    return choices[0] if len(choices) == 1 else {"oneOf": choices}


async def answer(client, tools, model, question: str, mode: str = "react",
                 max_steps: int = MAX_STEPS, topics: tuple[Topic, ...] = ()) -> Run:
    """Execute only advertised MCP tools and retain decisions plus observations."""
    available = {tool.name: tool.input_schema for tool in tools}
    catalog = "\n".join(f"- {tool.name}: {tool.description}" for tool in tools)
    budget = 2 if mode == "rag" else max_steps
    guidance = (
        "You have one tool call. First choose one tool and then answer from its result."
        if mode == "rag" else f"You have at most {budget} decisions including the final answer."
    )
    remaining = list(topics) if mode == "react" else []
    messages = [
        {"role": "system", "content": f"{SYSTEM}\n{guidance}\nTools:\n{catalog}"},
        {"role": "user", "content": question},
    ]
    trace = []
    evidence = {}
    seen = set()
    gaps = {}
    supported_topics = []
    excerpts = []
    for step in range(1, budget + 1):
        event = {"step": step}
        trace.append(event)
        if remaining:
            prompt = (
                f"Original question: {question}\n"
                f"Next topic to verify: {remaining[0].instruction}\n"
                "For this decision, choose the tool and arguments that best gather evidence "
                "for this topic. The pending topics are: "
                + " / ".join(topic.instruction for topic in remaining)
            )
        elif evidence:
            prompt = (
                f"Original question: {question}\n"
                "Read all the observations above and answer the original question directly. "
                "Return final if the available evidence covers the question. For an item or "
                "policy the sources do not mention, say that the documents do not say. "
                "For multi-part questions give a separate sentence for each part. "
                "Use an evidence ID for each observation you relied on."
            )
        else:
            prompt = f"Original question: {question}\nChoose the best tool to find direct evidence."
        try:
            request = [*messages, {"role": "user", "content": prompt}]
            if gaps and not remaining and supported_topics:
                summaries = await asyncio.gather(*(
                    model.decide([
                        {"role": "system", "content":
                         "Answer only the requested topic using the excerpt. Give concrete "
                         "facts in one or two short sentences, under 45 words. Include at most "
                         "two examples for a menu question. Describe the actual precaution "
                         "for an allergy question. Use plain text, without headings or lists."},
                        {"role": "user", "content": detail},
                    ], {}, [key]) for key, detail in supported_topics
                ))
                decision = {
                    "action": "final",
                    "answer": " ".join(summary["answer"].strip() for summary in summaries),
                    "sources": [key for key, _ in supported_topics],
                }
            else:
                decision = await model.decide(request, decision_schema(available, evidence, step, budget))
        except (ValueError, KeyError, IndexError, TypeError):
            event["error"] = "Model reply was not a valid decision object."
            messages.append({"role": "user", "content": event["error"]})
            continue
        except (httpx.HTTPError, OSError) as error:
            event["error"] = f"Model request failed ({type(error).__name__})."
            return Run(SAFE_STOP, [], trace, "model_error")

        event["decision"] = decision
        messages.append({"role": "assistant", "content": json.dumps(decision)})
        action = decision.get("action") if isinstance(decision, dict) else None
        if action == "final":
            text, selected = decision.get("answer"), decision.get("sources")
            if remaining:
                event["error"] = "A requested topic still needs a lookup."
            elif (isinstance(text, str) and text.strip() and isinstance(selected, list)
                    and selected and all(isinstance(key, str) and key in evidence for key in selected)):
                names = list(dict.fromkeys(name for key in [*gaps, *selected] for name in evidence[key]))
                use_excerpts = bool(excerpts) and len(excerpts) == len(supported_topics)
                supported_answer = " ".join(excerpts) if use_excerpts else text.strip()
                if use_excerpts:
                    event["rendered_excerpts"] = excerpts
                return Run(" ".join([*gaps.values(), supported_answer]), names, trace, "answered")
            else:
                event["error"] = "A final answer must contain text and cite valid evidence IDs."
        elif action == "tool":
            name, arguments = decision.get("name"), decision.get("arguments")
            try:
                if step == budget:
                    raise ValueError("Tool budget exhausted. The last decision is reserved for an answer.")
                if not isinstance(name, str) or name not in available:
                    raise ValueError("Unknown tool name. Choose an advertised tool.")
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be an object.")
                if set(arguments) - set(available[name].get("properties", {})):
                    raise ValueError("Unexpected tool argument.")
                validate(arguments, available[name])
                signature = (name, json.dumps(arguments, sort_keys=True))
                if signature in seen:
                    raise ValueError("This call already succeeded. Read its observation or change the query.")
                data = payload(await client.call_tool(name, arguments))
                seen.add(signature)
                observation_id = f"E{step}"
                names = source_names(data)
                if names:
                    evidence[observation_id] = names
                    if remaining:
                        topic = remaining.pop(0)
                        event["topic"] = topic.instruction
                        gap = topic.find_gap(data)
                        if gap:
                            gaps[observation_id] = gap
                            event["evidence_gap"] = gap
                        elif excerpt := topic.excerpt(data):
                            excerpts.append(excerpt)
                event["observation"] = {"id": observation_id, "data": data}
            except ValidationError as error:
                event["error"] = f"Invalid arguments: {error.message}"
            except ValueError as error:
                event["error"] = str(error)
            except Exception as error:
                event["error"] = f"MCP tool failed ({type(error).__name__})."
        else:
            event["error"] = "Choose action tool or final."

        if "observation" in event:
            observation = event["observation"]
            data = observation["data"]
            if isinstance(data, list) and data and isinstance(data[0], dict):
                data = "\n\n".join(f"[{item['source']}] {item['text']}" for item in data)
            elif isinstance(data, dict):
                data = f"[{data['source']}] {data['text']}"
            content = f"Tool observation {observation['id']}:\n{data}"
        else:
            content = f"Decision error: {event['error']}"
        messages.append({"role": "user", "content": content})
        if "topic" in event and "evidence_gap" not in event:
            verified = excerpt or content
            supported_topics.append((event["observation"]["id"], f"Topic: {event['topic']}\n{verified}"))
    return Run(SAFE_STOP, [], trace, "step_limit")
