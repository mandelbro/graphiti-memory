# Multi-Group Docker Compose Setup

This document explains how to configure and manage multiple Graphiti MCP instances using different group IDs in docker-compose.local.yml.

## Overview

The docker-compose configuration supports running multiple instances of the Graphiti MCP server, each with:
- A unique `GROUP_ID` for data isolation
- Dedicated port pairs (external OAuth port + internal MCP port)
- Independent OAuth configurations
- Shared Neo4j database backend

## Pre-configured Groups

### Default Group
- **Ports**: 8010 (OAuth), 8011 (MCP internal)
- **Group ID**: `default`
- **Service name**: `graphiti-mcp-default`
- **OAuth Client ID**: `graphiti-mcp-default`

### RepEngine Group
- **Ports**: 8020 (OAuth), 8021 (MCP internal)
- **Group ID**: `repengine`
- **Service name**: `graphiti-mcp-repengine`
- **OAuth Client ID**: `graphiti-mcp-repengine`

## Port Allocation Strategy

Each group instance requires two consecutive ports:
- **External port** (even number): OAuth wrapper endpoint
- **Internal port** (odd number): Internal MCP server (External + 1)

### Recommended Port Ranges
- 8010-8011: Default group
- 8020-8021: RepEngine
- 8030-8031: Available for new groups
- 8040-8041: Available for new groups
- 8050-8051: Available for new groups

## Adding a New Group

### Step 1: Choose Ports
Select an available port pair following the pattern:
- External: 8XXX0 (even number)
- Internal: 8XXX1 (odd number)

Example: 8030/8031 for the next group

### Step 2: Add Service Definition

Copy the template from docker-compose.local.yml and modify:

```yaml
graphiti-mcp-{GROUP_NAME}:
  <<: *graphiti-base
  container_name: graphiti-mcp-{GROUP_NAME}
  environment:
    <<: *graphiti-base-env
    GROUP_ID: {group_name}
    MCP_SERVER_PORT: {EXTERNAL_PORT}      # e.g., 8030
    MCP_INTERNAL_PORT: {INTERNAL_PORT}    # e.g., 8031
    OAUTH_CLIENT_ID: graphiti-mcp-{group_name}
    OAUTH_CLIENT_SECRET: ${OAUTH_CLIENT_SECRET_{GROUP_NAME}:-graphiti-secret-key-change-this-in-production}
    OAUTH_ISSUER: http://localhost:{EXTERNAL_PORT}
    OAUTH_AUDIENCE: graphiti-mcp-{group_name}
  ports:
    - "{EXTERNAL_PORT}:{EXTERNAL_PORT}"   # OAuth wrapper port
    - "{INTERNAL_PORT}:{INTERNAL_PORT}"   # Internal MCP port
  command: ["sh", "-c", "uv run python src/graphiti_mcp_server.py --transport sse --port {INTERNAL_PORT} & uv run python src/oauth_wrapper.py --port {EXTERNAL_PORT}"]
```

### Step 3: Example - Adding a "Marketing" Group

```yaml
graphiti-mcp-marketing:
  <<: *graphiti-base
  container_name: graphiti-mcp-marketing
  environment:
    <<: *graphiti-base-env
    GROUP_ID: marketing
    MCP_SERVER_PORT: 8030
    MCP_INTERNAL_PORT: 8031
    OAUTH_CLIENT_ID: graphiti-mcp-marketing
    OAUTH_CLIENT_SECRET: ${OAUTH_CLIENT_SECRET_MARKETING:-graphiti-secret-key-change-this-in-production}
    OAUTH_ISSUER: http://localhost:8030
    OAUTH_AUDIENCE: graphiti-mcp-marketing
  ports:
    - "8030:8030"
    - "8031:8031"
  command: ["sh", "-c", "uv run python src/graphiti_mcp_server.py --transport sse --port 8031 & uv run python src/oauth_wrapper.py --port 8030"]
```

### Step 4: Configure Environment Variables

Add to your `.env` file (optional, defaults are provided):

```bash
# Service Group OAuth Secret generated with `openssl rand -base64 48`
OAUTH_CLIENT_SECRET_{GROUP_ID}="your-secure-secret-key-here"
```

### Step 5: Start the Services

```bash
# Start all services
docker-compose -f docker-compose.local.yml up -d

# Or start only specific services
docker-compose -f docker-compose.local.yml up -d graphiti-mcp-marketing
```

## Managing Multiple Groups

### Start All Groups
```bash
docker-compose -f docker-compose.local.yml up -d
```

### Start Specific Group
```bash
docker-compose -f docker-compose.local.yml up -d graphiti-mcp-{GROUP_NAME}
```

### Stop Specific Group
```bash
docker-compose -f docker-compose.local.yml stop graphiti-mcp-{GROUP_NAME}
```

### View Logs for Specific Group
```bash
docker-compose -f docker-compose.local.yml logs -f graphiti-mcp-{GROUP_NAME}
```

### Check Status
```bash
docker-compose -f docker-compose.local.yml ps
```

## Architecture Details

### Shared Components
- **Neo4j Database**: All groups share the same Neo4j instance but use different `GROUP_ID` for data isolation
- **Base Configuration**: Common settings (LLM config, Neo4j connection) are shared via YAML anchors

### Isolated Components
- **Port Numbers**: Each group has unique external and internal ports
- **OAuth Configuration**: Each group has its own OAuth client ID, issuer, and audience
- **Group ID**: Used for data isolation within the shared Neo4j database

## Security Considerations

1. **OAuth Secrets**: Use strong, unique secrets for each group in production
2. **Environment Variables**: Store secrets in `.env` file (not committed to git)
3. **Port Exposure**: Only expose necessary ports; internal MCP ports are for container-to-container communication
4. **Network Isolation**: Consider using Docker networks for additional isolation if needed

## Troubleshooting

### Port Conflicts
If you get port conflict errors:
```bash
# Check which ports are in use
lsof -i :{PORT_NUMBER}

# Or use docker-compose to check
docker-compose -f docker-compose.local.yml ps
```

### Service Not Starting
Check logs:
```bash
docker-compose -f docker-compose.local.yml logs graphiti-mcp-{GROUP_NAME}
```

Common issues:
- Port already in use
- Neo4j not healthy
- Missing environment variables
- Incorrect OAuth configuration

### Testing Connectivity
```bash
# Test OAuth endpoint
curl http://localhost:{EXTERNAL_PORT}/health

# Test if service is responding
docker-compose -f docker-compose.local.yml exec graphiti-mcp-{GROUP_NAME} ps aux
```

## Best Practices

1. **Naming Convention**: Use descriptive, lowercase group names (e.g., `marketing`, `engineering`, `sales`)
2. **Port Management**: Document your port allocations to avoid conflicts
3. **Secret Management**: Use different OAuth secrets for each group
4. **Monitoring**: Set up logging and monitoring for each group instance
5. **Resource Limits**: Consider adding resource limits in production environments
6. **Backup Strategy**: Implement backup strategies for Neo4j data

## Advanced Configuration

### Adding Custom Environment Variables
You can add group-specific environment variables:

```yaml
environment:
  <<: *graphiti-base-env
  GROUP_ID: mygroup
  # Add custom variables
  CUSTOM_SETTING: value
  RATE_LIMIT: 1000
```

### Resource Limits
Add resource constraints:

```yaml
graphiti-mcp-mygroup:
  <<: *graphiti-base
  deploy:
    resources:
      limits:
        cpus: '0.5'
        memory: 512M
      reservations:
        cpus: '0.25'
        memory: 256M
```

### Health Checks
Add health checks for better orchestration:

```yaml
graphiti-mcp-mygroup:
  <<: *graphiti-base
  healthcheck:
    test: ["CMD", "curl", "-f", "http://localhost:{EXTERNAL_PORT}/health"]
    interval: 30s
    timeout: 10s
    retries: 3
    start_period: 40s
```
