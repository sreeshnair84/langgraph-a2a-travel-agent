# LangGraph A2A Travel Agent Project Instructions

This is a standalone web application that combines robust LangGraph agents with Google's Agent-to-Agent (A2A) protocol for travel planning services.

## Key Technologies & Frameworks

- **Backend**: FastAPI with Python 3.10+
- **AI Framework**: LangGraph (ReAct pattern)
- **Protocol**: Google's Agent-to-Agent (A2A) protocol
- **Frontend**: Modern HTML/CSS/JavaScript with real-time chat
- **Deployment**: Azure App Service with Azure Developer CLI (AZD)
- **Dependencies**: See pyproject.toml for complete list

## Code Style & Patterns

- Follow Python PEP 8 style guidelines
- Use type hints for all function parameters and return values
- Implement async/await patterns for I/O operations
- Use Pydantic models for data validation
- Follow FastAPI best practices for API design
- Maintain separation of concerns between agent logic and web interface

## Project Structure

- `src/agents/` - LangGraph agent logic and tools
- `src/a2a/` - A2A protocol integration and server factory
- `src/api/` - FastAPI REST endpoints for web interface
- `templates/` - Jinja2 HTML templates
- `static/` - CSS/JavaScript frontend assets
- `infra/` - Azure Bicep infrastructure as code
- `main.py` - FastAPI application entry point

## Application Entry Points

- **Full Application (Web + Agent)**: Run `python main.py`
  - Starts FastAPI server on port 8000 (default)
  - Serves frontend UI at `http://localhost:8000/`
  - Mounts agent A2A endpoints at `/a2a`
  - **Use this for local development with the UI**

- **Agent Backend Only**: Run `python -m src`
  - Starts only the A2A agent server (default port 10000)
  - Useful for headless operation or distributed deployment

## A2A Protocol Implementation

- Agent discovery through structured Agent Cards
- Task coordination and delegation between agents
- Streaming support for real-time responses
- Session management for conversation context
- Full compliance with A2A specification

## LangGraph Integration

- **TravelAgent**: ReAct agent using `create_react_agent`
- **Streaming**: Supports streaming of intermediate steps ("Looking up information...")
- **Tools**: Integrated currency exchange and travel planning tools
- **Persistence**: Uses `MemorySaver` for conversation checkpointing
- **Structure**:
    - `src/agents/travel_agent.py`: Agent definition and graph setup
    - `src/a2a/executor.py`: A2A Wrapper for the LangGraph agent

## Development Guidelines

- Always handle exceptions gracefully with appropriate logging
- Use environment variables for configuration (never hardcode secrets)
- Implement proper error handling for external API calls
- Follow async patterns for non-blocking operations
- Write descriptive docstrings for all public functions
- Include type hints and maintain backwards compatibility

## Azure Deployment

- Uses Azure App Service for hosting
- Application Insights for monitoring
- Environment variables for secure configuration
- Bicep templates for infrastructure as code
- AZD templates for streamlined deployment
