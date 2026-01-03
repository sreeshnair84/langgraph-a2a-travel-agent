"""Travel Agent using LangGraph ReAct pattern.

This module implements a travel planning agent following the official A2A SDK
patterns from a2aproject/a2a-samples. The agent uses LangGraph's create_react_agent
for reasoning and tool usage.
"""

from collections.abc import AsyncIterable
from typing import Any, Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel

from src.llm.provider import get_llm_model
from src.tools.currency import get_exchange_rate


# Global memory saver for conversation checkpointing
memory = MemorySaver()


class ResponseFormat(BaseModel):
    """Structured response format for the travel agent.
    
    This format ensures consistent responses with clear status indicators
    for the A2A protocol integration.
    """
    
    status: Literal['input_required', 'completed', 'error'] = 'input_required'
    message: str


class TravelAgent:
    """Travel Agent - specialized assistant for travel planning and currency conversions.
    
    This agent combines currency exchange information with travel activity planning,
    using the ReAct pattern for reasoning and tool usage.
    """

    SYSTEM_INSTRUCTION = (
        'You are a specialized travel planning assistant. '
        'Your purpose is to help travelers with:\n'
        '1. Currency exchange rates and conversions using the get_exchange_rate tool\n'
        '2. Travel itinerary planning and activity recommendations\n'
        '3. Budget planning and cost estimates\n\n'
        'When users ask about currency exchange:\n'
        '- Use the get_exchange_rate tool to get real-time rates\n'
        '- Provide clear, helpful explanations of the rates\n'
        '- Help with currency conversion calculations\n\n'
        'When users ask about travel planning:\n'
        '- Suggest popular activities and attractions\n'
        '- Provide itinerary recommendations based on their preferences\n'
        '- Consider budget constraints and time available\n'
        '- Combine currency information when relevant\n\n'
        'If you need more information to provide a complete answer, '
        'politely ask the user for the missing details.'
    )

    FORMAT_INSTRUCTION = (
        'Set response status to "input_required" if the user needs to provide more information to complete the request. '
        'Set response status to "error" if there is an error while processing the request. '
        'Set response status to "completed" if the request is complete and you have provided a full answer.'
    )

    SUPPORTED_CONTENT_TYPES = ['text', 'text/plain']

    def __init__(self):
        """Initialize the travel agent with LLM and tools."""
        self.model = get_llm_model()
        self.tools = [get_exchange_rate]

        # Create ReAct agent with checkpointing
        self.graph = create_react_agent(
            self.model,
            tools=self.tools,
            checkpointer=memory,
            prompt=self.SYSTEM_INSTRUCTION,
            # response_format=(self.FORMAT_INSTRUCTION, ResponseFormat), # TEMPORARILY DISABLED FOR COHERE DEBUGGING
        )

    async def stream(self, query: str, context_id: str) -> AsyncIterable[dict[str, Any]]:
        """Stream agent responses with intermediate updates.
        
        Args:
            query: User's query/message
            context_id: Unique context ID for conversation threading
            
        Yields:
            Dictionary with keys:
            - is_task_complete: bool
            - require_user_input: bool
            - content: str (message content)
        """
        inputs = {'messages': [('user', query)]}
        config = {'configurable': {'thread_id': context_id}}

        # Stream through the graph execution
        for item in self.graph.stream(inputs, config, stream_mode='values'):
            message = item['messages'][-1]
            
            # Detect tool calls
            if (
                isinstance(message, AIMessage)
                and message.tool_calls
                and len(message.tool_calls) > 0
            ):
                yield {
                    'is_task_complete': False,
                    'require_user_input': False,
                    'content': 'Looking up information...',
                }
            # Detect tool results
            elif isinstance(message, ToolMessage):
                yield {
                    'is_task_complete': False,
                    'require_user_input': False,
                    'content': 'Processing the information...',
                }

        # Get final response
        yield self.get_agent_response(config)

    def get_agent_response(self, config: dict) -> dict[str, Any]:
        """Extract response from agent state.
        
        Args:
            config: LangGraph configuration with thread_id
            
        Returns:
            Dictionary with task completion status and content
        """
        current_state = self.graph.get_state(config)
        structured_response = current_state.values.get('structured_response')
        
        if structured_response and isinstance(structured_response, ResponseFormat):
            if structured_response.status == 'input_required':
                return {
                    'is_task_complete': False,
                    'require_user_input': True,
                    'content': structured_response.message,
                }
            if structured_response.status == 'error':
                return {
                    'is_task_complete': False,
                    'require_user_input': True,
                    'content': structured_response.message,
                }
            if structured_response.status == 'completed':
                return {
                    'is_task_complete': True,
                    'require_user_input': False,
                    'content': structured_response.message,
                }

        # Fallback to last message content if no structured response
        messages = current_state.values.get('messages', [])
        if messages and isinstance(messages[-1], AIMessage):
            return {
                'is_task_complete': True,
                'require_user_input': False,
                'content': messages[-1].content,
            }

        # Default error response
        return {
            'is_task_complete': False,
            'require_user_input': True,
            'content': (
                'We are unable to process your request at the moment. '
                'Please try again.'
            ),
        }
