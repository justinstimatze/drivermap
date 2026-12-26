"""call_claude with a schema: a reply that doesn't match is resent once, then an error."""

import json
import subprocess

import pytest

import extract

SCHEMA = {
    "type": "object",
    "properties": {
        "passes": {"type": "boolean"},
        "issues": {
            "type": "array",
            "items": {"type": "object", "properties": {"field": {"type": "string"}}},
        },
    },
    "required": ["passes"],
}
GOOD = {"structured_output": {"passes": True, "issues": []}}


@pytest.fixture
def cli(monkeypatch):
    """Stand in for the claude CLI: answer with each envelope in turn, the last one repeating."""

    def install(*envelopes):
        calls = []

        def run(cmd, **kwargs):
            envelope = envelopes[min(len(calls), len(envelopes) - 1)]
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

        monkeypatch.setattr(extract.subprocess, "run", run)
        return calls

    return install


def test_matching_reply_is_not_resent(cli):
    calls = cli(GOOD)
    result = extract.call_claude("p", json_schema=SCHEMA)
    assert result["ok"] and result["parsed"] == GOOD["structured_output"]
    assert len(calls) == 1


BAD = [
    {"result": ""},
    {"result": '{"passes": tr'},
    {"structured_output": {"issues": []}},
    {"structured_output": {"passes": "yes"}},
    {"structured_output": {"passes": True, "issues": [{"field": 3}]}},
]


@pytest.mark.parametrize("bad", BAD)
def test_mismatch_is_resent_once(cli, bad):
    calls = cli(bad, GOOD)
    result = extract.call_claude("p", json_schema=SCHEMA)
    assert result["ok"] and result["parsed"] == GOOD["structured_output"]
    assert len(calls) == 2


@pytest.mark.parametrize("bad", BAD)
def test_second_mismatch_is_an_error(cli, bad):
    calls = cli(bad)
    result = extract.call_claude("p", json_schema=SCHEMA)
    assert not result["ok"] and result["parsed"] is None
    assert "does not match the schema" in result["error"]
    assert len(calls) == 2


def test_no_schema_is_left_alone(cli):
    calls = cli({"result": "plain text"})
    result = extract.call_claude("p")
    assert result == {"ok": True, "text": "plain text", "parsed": None, "error": None}
    assert len(calls) == 1
