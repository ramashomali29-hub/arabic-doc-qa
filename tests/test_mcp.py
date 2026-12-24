"""The MCP server, called through a real MCP client in the same process."""
import asyncio
import json
import sys
import types

import pytest
from mcp import Client

import mcp_server

ARTICLES = {"law.pdf": [{"number": 11, "page": 13, "text": "(35%) للبنوك"}]}


def call(tool, args):
    async def run():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(tool, args)
    return asyncio.run(run())


@pytest.fixture
def law(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    path.write_text(json.dumps(ARTICLES), encoding="utf-8")
    monkeypatch.setattr("articles.ARTICLES_PATH", str(path))


def test_tools_are_listed_and_read_only():
    async def run():
        async with Client(mcp_server.server) as client:
            return (await client.list_tools()).tools
    tools = asyncio.run(run())
    assert {t.name for t in tools} == {"search_law", "get_article", "calculate_income_tax"}
    assert all(t.annotations.read_only_hint for t in tools)


def test_calculate_income_tax():
    r = call("calculate_income_tax", {"annual_income": 20000})
    assert not r.is_error and r.structured_content["total_tax"] == "900.00"


def test_negative_income_is_an_error():
    assert call("calculate_income_tax", {"annual_income": -1}).is_error


def test_get_article(law):
    assert call("get_article", {"number": 11}).structured_content["results"][0]["page"] == 13
    assert call("get_article", {"number": 99}).structured_content["results"] == []


def test_search_law(monkeypatch):
    rag = types.ModuleType("rag")
    rag.search = lambda q: [{"text": "نص", "article": 11, "page": 13, "file": "law.pdf", "score": 0.7, "ocr": False}]
    monkeypatch.setitem(sys.modules, "rag", rag)
    assert call("search_law", {"query": "البنوك"}).structured_content["results"][0]["article"] == 11
