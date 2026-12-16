#!/bin/bash
# Run Graphiti Memory over SSE behind the OAuth wrapper that Claude Code expects.
# Clients connect to the wrapper on MCP_SERVER_PORT; it proxies to the server on MCP_INTERNAL_PORT.
set -euo pipefail

cd "$(dirname "$0")"

export MCP_SERVER_PORT=${MCP_SERVER_PORT:-8020}
export MCP_INTERNAL_PORT=${MCP_INTERNAL_PORT:-$((MCP_SERVER_PORT + 1))}

echo "Starting the MCP server on internal port $MCP_INTERNAL_PORT..."
uv run python src/graphiti_mcp_server.py --transport sse --port "$MCP_INTERNAL_PORT" "$@" &
MCP_PID=$!
trap 'kill "$MCP_PID" 2>/dev/null || true' EXIT

# Give the MCP server time to start
sleep 3

echo "Starting the OAuth wrapper on public port $MCP_SERVER_PORT..."
uv run python src/oauth_wrapper.py
