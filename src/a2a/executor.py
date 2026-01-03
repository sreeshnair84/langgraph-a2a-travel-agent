"""A2A Agent Executor for Travel Agent.

This module implements the AgentExecutor interface from the A2A SDK,
wrapping the LangGraph travel agent and handling protocol integration.

Pattern follows: a2aproject/a2a-samples/langgraph/app/agent_executor.py
"""

import logging

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    InternalError,
    InvalidParamsError,
    Part,
    TaskState,
    TextPart,
    UnsupportedOperationError,
)
from a2a.utils import new_task
from a2a.utils.errors import ServerError

from src.agents.travel_agent import TravelAgent


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TravelAgentExecutor(AgentExecutor):
    """Travel Agent Executor for A2A Protocol.
    
    This executor wraps the LangGraph TravelAgent and handles the A2A
    protocol integration using the SDK's TaskUpdater for simplified
    task state management.
    """

    def __init__(self):
        """Initialize the executor with a TravelAgent instance."""
        self.agent = TravelAgent()

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Execute agent request with A2A protocol support.
        
        Args:
            context: Request context containing user input and task info
            event_queue: Event queue for publishing task updates
            
        Raises:
            ServerError: If validation fails or execution error occurs
        """
        # Validate request
        error = self._validate_request(context)
        if error:
            raise ServerError(error=InvalidParamsError())

        # Get user input and task
        query = context.get_user_input()
        task = context.current_task
        if not task:
            task = new_task(context.message)  # type: ignore
            await event_queue.enqueue_event(task)
        
        # Create task updater for simplified state management
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        
        try:
            # Stream agent responses
            async for item in self.agent.stream(query, task.context_id):
                is_task_complete = item['is_task_complete']
                require_user_input = item['require_user_input']
                content = item['content']

                if not is_task_complete and not require_user_input:
                    # Intermediate working state
                    await updater.update_status(
                        TaskState.working,
                        content,
                    )
                elif require_user_input:
                    # Need more input from user
                    await updater.update_status(
                        TaskState.input_required,
                        content,
                        final=True,
                    )
                    break
                else:
                    # Task completed successfully
                    await updater.add_artifact(
                        [Part(root=TextPart(text=content))],
                        name='travel_result',
                    )
                    await updater.complete()
                    break

        except Exception as e:
            logger.error(f'An error occurred while streaming the response: {e}')
            raise ServerError(error=InternalError()) from e

    def _validate_request(self, context: RequestContext) -> bool:
        """Validate the incoming request.
        
        Args:
            context: Request context to validate
            
        Returns:
            bool: True if validation fails, False if valid
        """
        # Add custom validation logic here if needed
        # For now, accept all requests
        return False

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """Cancel the current task execution.
        
        Args:
            context: Request context
            event_queue: Event queue
            
        Raises:
            ServerError: Always raises as cancellation is not supported
        """
        raise ServerError(error=UnsupportedOperationError())
