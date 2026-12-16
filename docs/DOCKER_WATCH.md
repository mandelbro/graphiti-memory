# Developing Against the Docker Stack

Most work on Graphiti Memory happens with `uv` and `just test` on the host. Use the Docker stack when you need the whole thing running the way clients see it: Neo4j, the memory server and the OAuth wrapper on port 8020.

## Start it

```bash
cp .env.example .env    # docker-compose.yml refuses to start without it
just dev                # docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

`docker-compose.dev.yml` layers three changes over the base file:

- builds from `Dockerfile.dev` instead of `Dockerfile`;
- bind-mounts `src/`, `config/`, `pyproject.toml` and `uv.lock` read-only, so the container sees your working tree;
- watches the same paths, and rebuilds when `Dockerfile.dev` changes.

Ollama isn't part of the stack. The container reaches the Ollama on your host at `host.docker.internal:11434`, so pull `gemma4:12b` and `qwen3-embedding:0.6b` there first.

## Picking up changes

The memory server doesn't hot-reload. The bind mounts put your edits to `src/` and `config/` inside the container straight away, but the running process keeps the old code and config until it restarts:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml restart graphiti-mcp
```

`just dev` runs `up --build`, which doesn't start Compose's file watcher. To get the automatic rebuild on `Dockerfile.dev` changes, run `docker compose -f docker-compose.yml -f docker-compose.dev.yml watch` in another terminal (Compose 2.22 or later). Rebuild by hand after changing dependencies in `pyproject.toml` or `uv.lock`:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build -d graphiti-mcp
```

Without the dev override, as with `docker compose up -d`, `config/` is baked into the image. Rebuild after editing `config/models.local.yml` or a provider `*.local.yml`.

## Logs and shutdown

```bash
docker compose logs -f graphiti-mcp
docker compose down          # keeps the Neo4j volumes
```

For several memory groups side by side, use `docker-compose.local.yml` instead; see [MULTI_GROUP_SETUP.md](MULTI_GROUP_SETUP.md).
