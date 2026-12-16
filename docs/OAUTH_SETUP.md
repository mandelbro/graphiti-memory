# OAuth Wrapper for Claude Code

Claude Code probes an SSE MCP server for OAuth 2.1 discovery and dynamic client registration before it connects. The memory server speaks MCP, not OAuth, so a small FastAPI app (`src/oauth_wrapper.py`) sits in front of it. The wrapper answers the OAuth requests and proxies everything else to the memory server.

## How it fits together

| Process | Port | Role |
|---|---|---|
| `src/oauth_wrapper.py` | `MCP_SERVER_PORT` (8020) | Public. Serves OAuth metadata and registration, proxies `/sse` and `/messages/`. |
| `src/graphiti_mcp_server.py` | `MCP_INTERNAL_PORT` (8021) | The memory server, started with `--transport sse --port $MCP_INTERNAL_PORT`. |

Clients connect to `http://localhost:8020/sse`. The wrapper forwards to `http://localhost:$MCP_INTERNAL_PORT`, so both processes have to run on the same host or in the same container.

Endpoints the wrapper serves:

- `GET /.well-known/oauth-authorization-server` (also under `/sse/.well-known/…`): authorization server metadata
- `GET /.well-known/oauth-protected-resource`: protected resource metadata
- `POST /register`: dynamic client registration
- `GET|POST /sse` and `POST /messages/`: proxied to the memory server
- `GET /`: a small identity response, handy as a liveness check

## Configuration

The wrapper reads only environment variables; it takes no command-line flags.

```bash
MCP_SERVER_PORT=8020        # port the wrapper listens on
MCP_INTERNAL_PORT=8021      # port of the memory server it proxies to (falls back to 2401 if unset)
OAUTH_CLIENT_ID=graphiti-mcp
OAUTH_CLIENT_SECRET=...     # generate with: openssl rand -base64 48
OAUTH_ISSUER=http://localhost:8020
OAUTH_AUDIENCE=graphiti-mcp
```

Always set `MCP_INTERNAL_PORT`. The 2401 fallback doesn't match the server's own default port (8020), so leaving it unset breaks the proxy.

`OAUTH_ISSUER` is the only OAuth value the wrapper puts to work today: it becomes the base URL in the metadata responses, so it must match the address clients use. `OAUTH_CLIENT_ID`, `OAUTH_CLIENT_SECRET` and `OAUTH_AUDIENCE` are read but not yet checked against anything.

## Running it

**Docker Compose** (the usual way). The `graphiti-mcp` service in `docker-compose.yml` starts both processes in one container and publishes only port 8020. It needs a `.env` file in the repo root.

```bash
docker compose up -d
```

For one container per memory group, see [MULTI_GROUP_SETUP.md](MULTI_GROUP_SETUP.md).

**From a source checkout**, `run_with_oauth.sh` starts both, passing any extra flags to the server:

```bash
./run_with_oauth.sh --group-id my-project
```

Or by hand:

```bash
export MCP_SERVER_PORT=8020 MCP_INTERNAL_PORT=8021

# Terminal 1: the memory server on the internal port
uv run python src/graphiti_mcp_server.py --transport sse --port 8021 --group-id my-project

# Terminal 2: the wrapper on the public port
uv run python src/oauth_wrapper.py
```

## Checking the endpoints

```bash
curl http://localhost:8020/.well-known/oauth-authorization-server
curl http://localhost:8020/.well-known/oauth-protected-resource
curl -X POST http://localhost:8020/register \
  -H "Content-Type: application/json" \
  -d '{"client_name": "Test Client"}'
```

## Security

This wrapper exists to satisfy Claude Code's discovery handshake on a developer machine. It is not an authorization server.

- Tokens are not validated, and the advertised `/authorize` and `/token` endpoints aren't implemented. Anyone who can reach the port can read and write the memory graph. Keep it on localhost or a trusted network.
- Registered clients live in memory and disappear on restart.
- Replace the default `OAUTH_CLIENT_SECRET` (`graphiti-secret-key-change-this-in-production`) with a generated one anyway. It costs nothing now, and the default stops being harmless once the wrapper starts checking secrets.
