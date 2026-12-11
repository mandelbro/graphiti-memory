"""End-to-end check of the MCP server against local Ollama and Neo4j.

Starts the real server over stdio, adds three episodes to a unique throwaway group,
waits for ingestion, prints the resulting nodes and facts (with UUIDs so duplicates
can be told apart), then deletes only that group.

Usage (from the repo root, with Ollama and Neo4j running and .env holding the
Neo4j credentials):

    uv run python scripts/ollama_outcome_check.py              # gemma4:12b
    OUTCOME_MODEL=qwen3.8:27b uv run python scripts/ollama_outcome_check.py

Cleanup uses clear_data(group_ids=[group]) and never touches other groups.
"""

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from dotenv import dotenv_values
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.utils.maintenance.graph_data_operations import clear_data
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from neo4j import AsyncGraphDatabase

REPO = Path(__file__).resolve().parent.parent
NEO4J_URI = os.getenv("OUTCOME_NEO4J_URI", "bolt://localhost:7687")
MODEL = os.getenv("OUTCOME_MODEL", "gemma4:12b")
GROUP = f"ollama-outcome-{uuid.uuid4().hex[:8]}"
LOG = Path(os.getenv("OUTCOME_LOG", f"/tmp/{GROUP}.log"))
EPISODES = [
    (
        "prefs",
        "Chris prefers uv over pip for managing Python projects and uses just as the task runner.",
    ),
    (
        "stack",
        "The graphiti-memory project runs Neo4j 5.26 in Docker and uses Ollama with gemma4:12b for extraction.",
    ),
    (
        "team",
        "Dana reviews all pull requests for graphiti-memory and requires conventional commit messages.",
    ),
]


def payload(result):
    content = result.structuredContent
    if content:
        return content.get("result", content) if set(content) == {"result"} else content
    text = result.content[0].text if result.content else ""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"_text": text}


def items(response, key) -> list:
    found = response.get(key, []) if isinstance(response, dict) else response
    return found if isinstance(found, list) else []


async def ingest_and_search() -> tuple[list, list, float]:
    params = StdioServerParameters(
        command="uv",
        args=[
            "run",
            "python",
            "src/graphiti_mcp_server.py",
            "--transport",
            "stdio",
            "--group-id",
            GROUP,
        ],
        env={
            "LLM_PROVIDER": "ollama",
            "EMBEDDER_PROVIDER": "ollama",
            "OLLAMA_BASE_URL": "http://localhost:11434/v1",
            "OLLAMA_LLM_MODEL": MODEL,
            "OLLAMA_EMBEDDING_MODEL": "nomic-embed-text",
            "OLLAMA_EMBEDDING_DIM": "768",
            "NEO4J_URI": NEO4J_URI,
            "PATH": os.environ["PATH"],
            "HOME": os.environ["HOME"],
        },
        cwd=str(REPO),
    )
    with LOG.open("w") as errlog:
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                started = time.time()
                for name, body in EPISODES:
                    await session.call_tool(
                        "add_memory",
                        {"name": name, "episode_body": body, "group_id": GROUP},
                    )
                while time.time() - started < 600:
                    episodes = payload(
                        await session.call_tool(
                            "get_episodes", {"group_id": GROUP, "last_n": 10}
                        )
                    )
                    if len(items(episodes, "episodes")) >= len(EPISODES):
                        break
                    await asyncio.sleep(5)
                elapsed = time.time() - started
                nodes = payload(
                    await session.call_tool(
                        "search_memory_nodes",
                        {
                            "query": "Python tooling and project infrastructure",
                            "group_ids": [GROUP],
                            "max_nodes": 20,
                        },
                    )
                )
                facts = payload(
                    await session.call_tool(
                        "search_memory_facts",
                        {
                            "query": "who uses or reviews what",
                            "group_ids": [GROUP],
                            "max_facts": 20,
                        },
                    )
                )
                return items(nodes, "nodes"), items(facts, "facts"), elapsed


async def delete_group() -> int:
    creds = dotenv_values(REPO / ".env")
    user = creds.get("NEO4J_USER") or "neo4j"
    password = creds.get("NEO4J_PASSWORD") or ""
    driver = Neo4jDriver(NEO4J_URI, user, password)
    await clear_data(driver, group_ids=[GROUP])
    await driver.close()
    async with AsyncGraphDatabase.driver(NEO4J_URI, auth=(user, password)) as db:
        result = await db.execute_query(
            "MATCH (n {group_id: $g}) RETURN count(n) AS c", g=GROUP
        )
        return result.records[0]["c"]


async def main() -> None:
    print(f"model={MODEL} group={GROUP} server_log={LOG}")
    try:
        nodes, facts, elapsed = await ingest_and_search()
        print(f"ingested {len(EPISODES)} episodes in {elapsed:.0f}s")
        print(f"\nNODES ({len(nodes)}):")
        for node in nodes:
            print(f"  {node.get('uuid', '')[:8]}  {node.get('name')}")
        print(f"\nFACTS ({len(facts)}):  uuid  source->target  episodes  fact")
        for fact in facts:
            print(
                f"  {fact.get('uuid', '')[:8]}  {fact.get('source_node_uuid', '')[:8]}->"
                f"{fact.get('target_node_uuid', '')[:8]}  {len(fact.get('episodes') or [])}  {fact.get('fact')}"
            )
    finally:
        print(f"\nnodes left in group after cleanup: {await delete_group()}")


if __name__ == "__main__":
    asyncio.run(main())
