import uuid
import logging
from typing import Dict, Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.agents.travel_agent import TravelAgent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

# In-memory session store (in production, use Redis or database)
travel_agent = TravelAgent()
active_sessions: Dict[str, str] = {}


class ChatMessage(BaseModel):
    """Chat message model"""
    message: str
    session_id: str = None


class ChatResponse(BaseModel):
    """Chat response model"""
    response: str
    session_id: str
    is_complete: bool
    requires_input: bool


@router.post("/message", response_model=ChatResponse)
async def send_message(chat_message: ChatMessage):
    """Send a message to the travel agent and get a response
    
    Note: The LangGraph agent is streaming-first, so checking for the final response.
    """
    try:
        # Generate session ID if not provided
        session_id = chat_message.session_id or str(uuid.uuid4())
        
        # Store session
        active_sessions[session_id] = session_id
        
        # Consume the stream to get the final response
        last_response: Dict[str, Any] = None
        
        async for response_chunk in travel_agent.stream(chat_message.message, session_id):
            last_response = response_chunk
        
        if last_response:
             return ChatResponse(
                response=last_response.get('content', 'No response available'),
                session_id=session_id,
                is_complete=last_response.get('is_task_complete', False),
                requires_input=last_response.get('require_user_input', True)
            )
        else:
             return ChatResponse(
                response="No response from agent",
                session_id=session_id,
                is_complete=True,
                requires_input=False
            )
        
    except Exception as e:
        logger.error(f"Error processing chat message: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stream")
async def stream_message(chat_message: ChatMessage):
    """Stream a response from the travel agent"""
    try:
        # Generate session ID if not provided
        session_id = chat_message.session_id or str(uuid.uuid4())
        
        # Store session
        active_sessions[session_id] = session_id
        
        async def generate_response():
            """Generate streaming response"""
            try:
                # Use the same session_id as context_id for the agent
                async for partial in travel_agent.stream(
                    chat_message.message, session_id
                ):
                    # Format as SSE (Server-Sent Events)
                    content = partial.get('content', '')
                    is_complete = partial.get('is_task_complete', False)
                    requires_input = partial.get('require_user_input', False)
                    
                    response_data = {
                        "content": content,
                        "session_id": session_id,
                        "is_complete": is_complete,
                        "requires_input": requires_input
                    }
                    
                    # Ensure JSON serialization for SSE data
                    import json
                    yield f"data: {json.dumps(response_data)}\n\n"
                    
                    if is_complete or requires_input:
                        break
                        
            except Exception as e:
                logger.error(f"Error in streaming response: {e}")
                import json
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
        
        return StreamingResponse(
            generate_response(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
        
    except Exception as e:
        logger.error(f"Error setting up streaming: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions")
async def get_active_sessions():
    """Get list of active chat sessions"""
    return {"active_sessions": list(active_sessions.keys())}


@router.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear a specific chat session"""
    if session_id in active_sessions:
        del active_sessions[session_id]
        return {"message": f"Session {session_id} cleared"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")
