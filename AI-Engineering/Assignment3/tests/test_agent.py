"""Regression coverage for the agent's recovery and stopping paths."""

import unittest
from types import SimpleNamespace

from kettle.assistant import SAFE_STOP, Topic, answer


SEARCH = SimpleNamespace(
    name="search", description="Search café documents.",
    input_schema={
        "type": "object", "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
)


class Model:
    def __init__(self, *decisions):
        self.decisions = iter(decisions)
        self.histories = []

    async def decide(self, messages, schema, final_sources=None):
        self.histories.append(list(messages))
        return next(self.decisions)


class Client:
    def __init__(self, fail_first=False):
        self.calls = []
        self.fail_first = fail_first

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("test transport error")
        return SimpleNamespace(
            is_error=False, structured_content={"result": [
                {"source": "faq.txt", "text": "Dogs are welcome on the terrace."}
            ]},
        )


def call(name="search", arguments=None):
    return {"action": "tool", "name": name,
            "arguments": {"query": "animals"} if arguments is None else arguments}


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_recovery_after_unknown_tool_bad_arguments_and_error(self):
        client = Client(fail_first=True)
        model = Model(call("missing"), call(arguments={"query": 2}), call(), call(),
                      {"action": "final", "answer": "Dogs can sit outdoors.", "sources": ["E4"]})
        run = await answer(client, [SEARCH], model, "Can dogs sit outdoors?")
        self.assertEqual(run.status, "answered")
        self.assertEqual(run.sources, ["faq.txt"])
        self.assertEqual(len(client.calls), 2)
        self.assertIn("Unknown tool", run.trace[0]["error"])
        self.assertIn("Invalid arguments", run.trace[1]["error"])
        self.assertIn("MCP tool failed", run.trace[2]["error"])
        self.assertIn("Dogs are welcome", model.histories[-1][-2]["content"])

    async def test_repeated_success_is_blocked_and_step_limit_stops(self):
        client = Client()
        model = Model(call(), call(), call())
        run = await answer(client, [SEARCH], model, "Pets?", max_steps=3)
        self.assertEqual(len(client.calls), 1)
        self.assertIn("already succeeded", run.trace[1]["error"])
        self.assertEqual((run.status, run.answer), ("step_limit", SAFE_STOP))

    async def test_one_shot_rejects_unsupported_final(self):
        model = Model(call(), {"action": "final", "answer": "Claim", "sources": ["E9"]})
        run = await answer(Client(), [SEARCH], model, "Pets?", mode="rag")
        self.assertEqual(run.status, "step_limit")
        self.assertIn("cite valid evidence", run.trace[-1]["error"])

    async def test_leaves_room_for_final_in_single_call_mode(self):
        client = Client()
        model = Model(call(), call(arguments={"query": "different"}))
        run = await answer(client, [SEARCH], model, "Pets?", mode="rag")
        self.assertEqual(len(client.calls), 1)
        self.assertIn("budget exhausted", run.trace[-1]["error"])

    async def test_cat_gap_survives_final_answer_generation(self):
        gap = "The retrieved policy does not confirm whether cats are allowed."
        topic = Topic("Outdoor pet policy", ("cat", "cats"), gap)
        model = Model(call(), {"action": "final", "answer": "Dogs can sit outdoors.", "sources": ["E1"]})
        run = await answer(Client(), [SEARCH], model, "May I bring my cat?", topics=(topic,))
        self.assertEqual(run.status, "answered")
        self.assertEqual(run.trace[0]["evidence_gap"], gap)
        self.assertIn(gap, run.answer)
