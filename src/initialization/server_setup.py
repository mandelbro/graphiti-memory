"""
Server setup and configuration module.

Contains functions for parsing CLI arguments, initializing server configuration,
and running the MCP server with the appropriate transport.
"""

import argparse
import logging
import os
from typing import TYPE_CHECKING

from mcp.server.fastmcp import FastMCP

from src.config.embedder_config import (
    DEFAULT_EMBEDDER_MODEL,
    DEFAULT_OLLAMA_EMBEDDING_DIM,
)
from src.config.llm_config import DEFAULT_LLM_MODEL, SMALL_LLM_MODEL
from src.config.provider_selection import VALID_PROVIDERS
from src.ollama_client import DEFAULT_OLLAMA_LLM_MODEL

from ..utils.initialization_state import initialization_manager
from .graphiti_client import initialize_graphiti

if TYPE_CHECKING:
    from src.config import GraphitiConfig, MCPConfig

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the server's CLI parser (also used by tests to get realistic namespaces)."""
    parser = argparse.ArgumentParser(description="Run the Graphiti Memory MCP server")
    parser.add_argument(
        "--group-id",
        help="Namespace for the graph. This is an arbitrary string used to organize related data. "
        "(default: 'default')",
    )
    parser.add_argument(
        "--transport",
        choices=["sse", "stdio"],
        default="sse",
        help="Transport to use for communication with the client. (default: sse)",
    )
    parser.add_argument(
        "--model",
        help=f"LLM model for openai / azure_openai. (default: the provider YAML, else {DEFAULT_LLM_MODEL})",
    )
    parser.add_argument(
        "--small-model",
        help=f"Small LLM model for openai / azure_openai. (default: the provider YAML, else {SMALL_LLM_MODEL})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Temperature setting for the LLM (0.0-2.0). Lower values make output more deterministic. (default: the provider YAML's llm.temperature)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Maximum tokens for LLM responses (default: 8192)",
    )
    parser.add_argument(
        "--destroy-graph",
        action="store_true",
        help="Delete every group in the database at startup. There is no undo.",
    )
    parser.add_argument(
        "--use-custom-entities",
        action="store_true",
        help="Enable entity extraction using the predefined ENTITY_TYPES",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("MCP_SERVER_HOST"),
        help="Host to bind the MCP server to (default: MCP_SERVER_HOST environment variable)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MCP_SERVER_PORT", "8020")),
        help="Port to bind the MCP server to (default: MCP_SERVER_PORT environment variable or 8020)",
    )
    # Provider selection (per role)
    parser.add_argument(
        "--llm-provider",
        choices=VALID_PROVIDERS,
        help="Provider for the LLM role (default: ollama)",
    )
    parser.add_argument(
        "--embedder-provider",
        choices=VALID_PROVIDERS,
        help="Provider for the embedder role (default: ollama)",
    )
    # Ollama configuration arguments
    parser.add_argument(
        "--use-ollama",
        type=lambda x: x.lower() == "true",
        help="DEPRECATED: use --llm-provider and --embedder-provider. "
        "true selects ollama for both roles; any other value selects openai "
        "(or azure_openai when an Azure endpoint is set).",
    )
    parser.add_argument(
        "--ollama-base-url",
        help="Ollama base URL (default: http://localhost:11434/v1)",
    )
    parser.add_argument(
        "--ollama-llm-model",
        help=f"Ollama LLM model name (default: {DEFAULT_OLLAMA_LLM_MODEL})",
    )
    parser.add_argument(
        "--ollama-embedding-model",
        help=f"Ollama embedding model name (default: {DEFAULT_EMBEDDER_MODEL})",
    )
    parser.add_argument(
        "--ollama-embedding-dim",
        type=int,
        help=f"Ollama embedding dimension (default: {DEFAULT_OLLAMA_EMBEDDING_DIM})",
    )
    return parser


async def initialize_server(
    mcp: FastMCP,
) -> tuple["MCPConfig", "GraphitiConfig", object]:
    """Parse CLI arguments and initialize the Graphiti server configuration."""
    # Import config classes here to avoid circular imports
    from src.config import GraphitiConfig, MCPConfig

    args = build_parser().parse_args()

    # Build configuration from CLI arguments and environment variables
    config = GraphitiConfig.from_cli_and_env(args)

    # Log the group ID configuration
    if args.group_id:
        logger.info(f"Using provided group_id: {config.group_id}")
    else:
        logger.info(f"Generated random group_id: {config.group_id}")

    # Log entity extraction configuration
    if config.use_custom_entities:
        logger.info("Entity extraction enabled using predefined ENTITY_TYPES")
    else:
        logger.info("Entity extraction disabled (no custom entities will be used)")

    # Log LLM configuration
    if config.llm.use_ollama:
        logger.info(f"Using Ollama LLM: {config.llm.ollama_llm_model}")
        logger.info(f"Ollama base URL: {config.llm.ollama_base_url}")
        logger.info(f"LLM temperature: {config.llm.temperature}")
        logger.info(f"LLM max tokens: {config.llm.max_tokens}")
    else:
        logger.info(f"Using {config.llm.provider} LLM: {config.llm.model}")
        logger.info(f"LLM temperature: {config.llm.temperature}")
        logger.info(f"LLM max tokens: {config.llm.max_tokens}")

    # Log embedder configuration
    if config.embedder.use_ollama:
        logger.info(f"Using Ollama embedder: {config.embedder.ollama_embedding_model}")
        logger.info(f"Embedding dimension: {config.embedder.ollama_embedding_dim}")
    else:
        logger.info(
            f"Using {config.embedder.provider} embedder: {config.embedder.model}"
        )

    # Initialize Graphiti
    graphiti_client = await initialize_graphiti(config)

    if args.host:
        logger.info(f"Setting MCP server host to: {args.host}")
        # Set MCP server host from CLI or env
        mcp.settings.host = args.host

    if args.port:
        logger.info(f"Setting MCP server port to: {args.port}")
        # Set MCP server port from CLI or env
        mcp.settings.port = args.port

    # Return MCP configuration and other objects
    return MCPConfig.from_cli(args), config, graphiti_client


async def run_mcp_server(
    mcp: FastMCP,
) -> None:
    """Run the MCP server in the current event loop."""
    try:
        # Mark initialization as started
        await initialization_manager.start_initialization()

        # Initialize the server
        mcp_config, config, graphiti_client = await initialize_server(mcp)

        # Mark initialization as completed
        await initialization_manager.complete_initialization()

        # Run the server with stdio transport for MCP in the same event loop
        logger.info(f"Starting MCP server with transport: {mcp_config.transport}")
        if mcp_config.transport == "stdio":
            await mcp.run_stdio_async()
        elif mcp_config.transport == "sse":
            logger.info(
                f"Running MCP server with SSE transport on {mcp.settings.host}:{mcp.settings.port}"
            )
            await mcp.run_sse_async()
    except Exception as e:
        # Mark initialization as failed
        await initialization_manager.fail_initialization(str(e))
        logger.error(f"Failed to start MCP server: {str(e)}")
        raise
