# Running Several Memory Groups with Docker Compose

A memory group is a `group_id` partition of the graph. Each running memory server reads and writes one group, so giving each project or agent its own memory means running one server per group. They all share a single Neo4j instance. Isolation comes from `group_id`, not from separate databases.

`docker-compose.local.example.yml` sets this up: one Neo4j service, plus one container per group running the memory server behind the OAuth wrapper ([OAUTH_SETUP.md](OAUTH_SETUP.md)).

## Getting started

```bash
cp docker-compose.local.example.yml docker-compose.local.yml   # gitignored; your personal copy
cp .env.example .env                                           # required by every group service
just start default      # up -d graphiti-mcp-default, then follow its logs
```

`just start|stop|restart|logs <group>` work on the service `graphiti-mcp-<group>` in `docker-compose.local.yml`. Plain Compose works too:

```bash
docker compose -f docker-compose.local.yml up -d                       # every group
docker compose -f docker-compose.local.yml up -d graphiti-mcp-designer # one group
docker compose -f docker-compose.local.yml ps
```

The example file ships three groups:

| Service | `--group-id` | Wrapper port | Server port |
|---|---|---|---|
| `graphiti-mcp-default` | `default` | 8020 | 8021 |
| `graphiti-mcp-designer` | `designer` | 8030 | 8031 |
| `graphiti-mcp-researcher` | `researcher` | 8040 | 8041 |

Point each client at its group's wrapper port, for example `http://localhost:8030/sse` for `designer`.

## Port pairs

Each group uses two ports: the wrapper on an even port and the memory server on the next one up (8030 and 8031, and so on). Pick the next free pair in steps of ten.

The server port is published in the example file, which is convenient for debugging. Clients should go through the wrapper port. If you don't need direct access, remove the second `ports` entry.

## Adding a group

Copy an existing group service and change the name and ports. The `x-graphiti-base` and `x-graphiti-env` anchors carry the shared build, `.env` file, Neo4j connection and Ollama settings.

```yaml
graphiti-mcp-marketing:
  <<: *graphiti-base
  container_name: graphiti-mcp-marketing
  environment:
    <<: *graphiti-base-env
    GROUP_ID: marketing
    MCP_SERVER_PORT: 8050      # wrapper port
    MCP_INTERNAL_PORT: 8051    # server port the wrapper proxies to
    OAUTH_CLIENT_ID: graphiti-mcp-marketing
    OAUTH_CLIENT_SECRET: ${OAUTH_CLIENT_SECRET_MARKETING:-graphiti-secret-key-change-this-in-production}
    OAUTH_ISSUER: http://localhost:8050
    OAUTH_AUDIENCE: graphiti-mcp-marketing
  ports:
    - "8050:8050"
    - "8051:8051"
  command: ["sh", "-c", "uv run python src/graphiti_mcp_server.py --transport sse --port 8051 --group-id=marketing & uv run python src/oauth_wrapper.py"]
```

Three things have to agree, or the group silently lands somewhere else:

- **`--group-id` in `command`** is what selects the group. The server doesn't read the `GROUP_ID` environment variable; it's only a label. Without the flag the server writes to `default`.
- **`MCP_SERVER_PORT` and `MCP_INTERNAL_PORT`** configure the wrapper. It reads them from the environment and ignores command-line flags, so the `--port 8020` in the example file's wrapper commands has no effect.
- **`--port` on the memory server** must equal `MCP_INTERNAL_PORT`.

Then give the group its own secret in `.env`:

```bash
# generate with: openssl rand -base64 48
OAUTH_CLIENT_SECRET_MARKETING="..."
```

## Embedders across groups

Every group service shares the embedder settings from `x-graphiti-env` (`qwen3-embedding:0.6b` at 1024 in the example). The server records which embedder wrote each group. If you change the embedder, each existing group stays protected until it is migrated: search falls back to keywords with a notice, and writes pause. `graphiti-memory-embeddings migrate --all` re-embeds the groups one after another, and `stamp` records a group whose vectors didn't actually change. From a source checkout that's `just embeddings …`; see [Embedding migration](../README.md#changing-the-embedding-model) for the flags and the safe order of steps.

Config edits (`config/models.local.yml`, `config/providers/*.local.yml`) are baked into the image. Rebuild after changing them with `just rebuild`, then `just start <group>` again.

## Security

- Give every group its own generated `OAUTH_CLIENT_SECRET_<GROUP>` in `.env`, and never commit `.env`.
- The wrapper doesn't validate tokens, so anyone who can reach a port can use that group's memory. Publish ports on localhost or a trusted network only.
- `clear_graph` deletes only the calling server's group, but every group still lives in the same Neo4j. A backup of Neo4j backs up all of them, and so does a restore.

## Troubleshooting

```bash
just logs marketing                       # follow one group's logs
lsof -i :8050                             # who already holds the port
curl http://localhost:8050/               # the wrapper answers with its identity
```

A group that won't start is usually one of: a port already taken, Neo4j not healthy yet, a missing `.env`, or an embedder that Ollama hasn't pulled.
