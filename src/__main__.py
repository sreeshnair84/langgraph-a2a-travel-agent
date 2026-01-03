"""LangGraph Travel Agent with A2A Protocol.

This is the main entry point for the travel agent application, following
the official A2A SDK patterns from a2aproject/a2a-samples.

Pattern follows: a2aproject/a2a-samples/langgraph/app/__main__.py
"""

import logging
import os
import sys

import click
import httpx
import uvicorn

from src.a2a.factory import create_a2a_app, MissingConfigError


load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MissingConfigError(Exception):
    """Exception for missing configuration."""


@click.command()
@click.option('--host', 'host', default='0.0.0.0')
@click.option('--port', 'port', default=10000)
def main(host, port):
    """Start the LangGraph Travel Agent A2A server."""
    try:
        # Create and run server using shared factory
        server = create_a2a_app(host, port)
        
        # Run the server
        uvicorn.run(server.build(), host=host, port=port)

    except MissingConfigError as e:
        logger.error(f'Configuration Error: {e}')
        sys.exit(1)
    except Exception as e:
        logger.error(f'An error occurred during server startup: {e}')
        sys.exit(1)


if __name__ == '__main__':
    main()
