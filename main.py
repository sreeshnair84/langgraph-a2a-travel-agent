import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from dotenv import load_dotenv

# Load environment variables first
load_dotenv()

from src.api.chat import router as chat_router
from src.a2a.factory import create_a2a_app

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for cleanup
httpx_client: httpx.AsyncClient = None
a2a_app = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan"""
    global httpx_client, a2a_app
    
    # Startup
    logger.info("Starting LangGraph Travel Agent with A2A integration...")
    httpx_client = httpx.AsyncClient(timeout=30)
    
    # Initialize A2A server
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    
    # Create the A2A app using the shared factory
    a2a_app = create_a2a_app(host, port)
    
    # Mount A2A endpoints to the main app
    # Note: create_a2a_app returns a Starlette app wrapper, we need to build it to get the ASGI app
    app.mount("/a2a", a2a_app.build(), name="a2a")
    
    logger.info(
        f"A2A server mounted at /a2a - Agent Card available at "
        f"http://{host}:{port}/a2a/"
    )
    
    yield
    
    # Shutdown
    logger.info("Shutting down LangGraph Travel Agent...")
    if httpx_client:
        await httpx_client.aclose()


# Create FastAPI app
app = FastAPI(
    title="LangGraph Travel Agent",
    description=(
        "A standalone web application for LangGraph A2A Travel Agent"
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Mount static files
static_path = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_path), name="static")

# Setup templates
templates_path = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=templates_path)

# Include API routes
app.include_router(chat_router, prefix="/api")


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main chat interface"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health_check():
    """Health check endpoint for Azure App Service"""
    return {"status": "healthy", "service": "langgraph-travel-agent"}


@app.get("/agent-card")
async def get_agent_card():
    """Expose the A2A Agent Card for discovery"""
    if a2a_app:
        return a2a_app._agent_card
    return {"error": "A2A server not initialized"}


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    debug = os.getenv("DEBUG", "false").lower() == "true"
    
    uvicorn.run(app, host=host, port=port, reload=debug)
