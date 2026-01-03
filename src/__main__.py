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

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import (
    BasePushNotificationSender,
    InMemoryPushNotificationConfigStore,
    InMemoryTaskStore,
)
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
)
from dotenv import load_dotenv

from src.a2a.executor import TravelAgentExecutor
from src.agents.travel_agent import TravelAgent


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
        # Validate required environment variables
        model_source = os.getenv('MODEL_SOURCE', 'cohere')
        
        if model_source == 'google':
            if not os.getenv('GOOGLE_API_KEY'):
                raise MissingConfigError(
                    'GOOGLE_API_KEY environment variable not set.'
                )
        elif model_source == 'cohere':
            if not os.getenv('COHERE_API_KEY'):
                raise MissingConfigError(
                    'COHERE_API_KEY environment variable not set.'
                )
        elif model_source == 'azure_openai':
            if not os.getenv('AZURE_OPENAI_ENDPOINT'):
                raise MissingConfigError(
                    'AZURE_OPENAI_ENDPOINT environment variable not set.'
                )
            if not os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME'):
                raise MissingConfigError(
                    'AZURE_OPENAI_DEPLOYMENT_NAME environment variable not set.'
                )

        # Define agent capabilities
        capabilities = AgentCapabilities(
            streaming=True,
            push_notifications=True
        )
        
        # Define agent skills
        skill_travel_planning = AgentSkill(
            id='travel_planning',
            name='Travel Planning & Currency Exchange',
            description=(
                'Comprehensive travel planning assistant that helps with currency '
                'exchange rates, travel itineraries, activity recommendations, and '
                'budget planning. Uses real-time Frankfurter API for currency conversions.'
            ),
            tags=['travel', 'planning', 'currency', 'exchange', 'itinerary', 'langgraph'],
            examples=[
                'What is the exchange rate between USD and EUR?',
                'Plan a 3-day itinerary for Paris with a budget of $500',
                'How much is 1000 USD in INR?',
                'Suggest activities for a weekend trip to Tokyo',
                'I need a budget-friendly travel plan for Rome including currency info',
            ],
        )
        
        # Create agent card
        host_override = os.getenv('HOST_OVERRIDE', f'{host}:{port}')
        agent_card = AgentCard(
            name='LangGraph Travel Agent',
            description=(
                'AI-powered travel planning assistant built with LangGraph. '
                'Provides currency exchange information and personalized travel '
                'itineraries using the A2A protocol.'
            ),
            url=f'http://{host_override}/',
            version='1.0.0',
            default_input_modes=TravelAgent.SUPPORTED_CONTENT_TYPES,
            default_output_modes=TravelAgent.SUPPORTED_CONTENT_TYPES,
            capabilities=capabilities,
            skills=[skill_travel_planning],
        )

        # Setup A2A server components
        httpx_client = httpx.AsyncClient()
        push_config_store = InMemoryPushNotificationConfigStore()
        push_sender = BasePushNotificationSender(
            httpx_client=httpx_client,
            config_store=push_config_store
        )
        
        request_handler = DefaultRequestHandler(
            agent_executor=TravelAgentExecutor(),
            task_store=InMemoryTaskStore(),
            push_config_store=push_config_store,
            push_sender=push_sender
        )
        
        # Create A2A Starlette application
        server = A2AStarletteApplication(
            agent_card=agent_card,
            http_handler=request_handler
        )

        logger.info(f'Starting LangGraph Travel Agent on {host}:{port}')
        logger.info(f'Agent Card available at http://{host}:{port}/')
        logger.info(f'Using LLM provider: {model_source}')
        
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
