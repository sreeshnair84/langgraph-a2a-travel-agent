# LangGraph Travel Agent with A2A Protocol

An AI-powered travel planning assistant built with **LangGraph** and the **official A2A (Agent-to-Agent) Protocol SDK**. This agent provides currency exchange information and personalized travel itineraries using modern agentic AI patterns.

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3.18+-green.svg)](https://langchain-ai.github.io/langgraph/)
[![A2A Protocol](https://img.shields.io/badge/A2A-0.3.0+-orange.svg)](https://a2a-protocol.org/)

## 🌟 Features

- **🤖 LangGraph ReAct Agent**: Intelligent reasoning and tool usage with conversation memory
- **💱 Real-time Currency Exchange**: Live rates via Frankfurter API
- **✈️ Travel Planning**: Personalized itineraries and activity recommendations
- **🔄 A2A Protocol**: Standardized agent-to-agent communication
- **📡 Streaming Support**: Real-time response updates
- **💬 Multi-turn Conversations**: Context-aware dialogue with MemorySaver
- **🔐 Azure Integration**: Managed identity support for Azure OpenAI
- **🎯 Multiple LLM Providers**: Google Gemini, Cohere, or Azure OpenAI

## 🏗️ Architecture

```
A2AStarletteApplication
 └── DefaultRequestHandler (A2A SDK)
     └── TravelAgentExecutor
         └── LangGraph ReAct Agent
             ├── get_exchange_rate tool
             └── LLM (Gemini/Cohere/Azure OpenAI)
```

**Key Components**:
- **LangGraph**: Orchestration with `create_react_agent` (no custom state graphs needed)
- **LangChain**: Direct LLM integration (ChatGoogleGenerativeAI, ChatOpenAI, AzureChatOpenAI)
- **A2A SDK**: Official protocol implementation (A2AStarletteApplication, DefaultRequestHandler, TaskUpdater)
- **MemorySaver**: Built-in conversation checkpointing

## 🚀 Quick Start

### Prerequisites

- Python 3.12 or higher
- API key for one of:
  - Google Gemini (recommended for testing)
  - Cohere
  - Azure OpenAI

### Local Development

1. **Clone the repository**:
   ```bash
   git clone https://github.com/sreeshnair84/langgraph-travel-agent.git
   cd langgraph-travel-agent
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your API key
   ```

   For Google Gemini (default):
   ```env
   MODEL_SOURCE=google
   GOOGLE_API_KEY=your_api_key_here
   ```

   For Cohere:
   ```env
   MODEL_SOURCE=cohere
   COHERE_API_KEY=your_api_key_here
   ```

   For Azure OpenAI:
   ```env
   MODEL_SOURCE=azure_openai
   AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
   AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o
   AZURE_OPENAI_API_KEY=your_api_key_here
   ```

4. **Run the agent**:
   ```bash
   # Default (port 10000)
   python -m src

   # Custom host/port
   python -m src --host 0.0.0.0 --port 8080
   ```

5. **Access the agent**:
   - Agent Card: `http://localhost:10000/`
   - A2A endpoints are automatically available

### Testing the Agent

**Simple currency query**:
```bash
curl -X POST http://localhost:10000 \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "message/send",
    "params": {
      "message": {
        "kind": "message",
        "parts": [{"kind": "text", "text": "What is 100 USD in EUR?"}],
        "role": "user"
      }
    },
    "id": "1"
  }'
```

**Multi-turn conversation**:
```bash
# First message
curl -X POST http://localhost:10000 \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "message/send",
    "params": {
      "message": {
        "kind": "message",
        "parts": [{"kind": "text", "text": "Plan a 3-day trip to Paris"}],
        "role": "user"
      }
    },
    "id": "1"
  }'

# Follow-up (use contextId from previous response)
curl -X POST http://localhost:10000 \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "message/send",
    "params": {
      "message": {
        "kind": "message",
        "contextId": "<context-id-from-response>",
        "parts": [{"kind": "text", "text": "What about currency exchange?"}],
        "role": "user"
      }
    },
    "id": "2"
  }'
```

## ☁️ Azure Deployment

### Deploy with Azure Developer CLI

1. **Install Azure Developer CLI**:
   ```bash
   # Windows
   winget install microsoft.azd

   # macOS
   brew install azure-dev
   ```

2. **Login to Azure**:
   ```bash
   azd auth login
   ```

3. **Deploy**:
   ```bash
   azd up
   ```

   This will:
   - Create Azure resources (App Service, Azure OpenAI)
   - Deploy the application
   - Configure managed identity
   - Set up environment variables

### Manual Deployment

See [infra/README.md](infra/README.md) for detailed Bicep deployment instructions.

## 📁 Project Structure

```
langgraph-travel-agent/
├── src/
│   ├── __main__.py              # Application entry point (A2AStarletteApplication)
│   ├── llm/
│   │   └── provider.py          # LLM provider abstraction (Gemini/Cohere/Azure)
│   ├── agents/
│   │   └── travel_agent.py      # LangGraph ReAct agent
│   ├── tools/
│   │   └── currency.py          # Currency exchange tool (@tool decorator)
│   └── a2a/
│       └── executor.py          # A2A protocol executor (TaskUpdater)
├── infra/                       # Azure Bicep infrastructure
├── static/                      # Web UI assets (optional)
├── templates/                   # Web UI templates (optional)
├── requirements.txt             # Python dependencies
├── pyproject.toml              # Project metadata
└── .env.example                # Environment configuration template
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `MODEL_SOURCE` | LLM provider (`google`, `cohere`, `azure_openai`) | No | `google` |
| `GOOGLE_API_KEY` | Google Gemini API key | If using Gemini | - |
| `COHERE_API_KEY` | Cohere API key | If using Cohere | - |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint | If using Azure | - |
| `AZURE_OPENAI_DEPLOYMENT_NAME` | Azure OpenAI deployment | If using Azure | - |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key (optional with managed identity) | No | - |
| `HOST` | Server host | No | `0.0.0.0` |
| `PORT` | Server port | No | `10000` |

### Switching LLM Providers

Simply change the `MODEL_SOURCE` environment variable:

```bash
# Use Google Gemini
export MODEL_SOURCE=google
export GOOGLE_API_KEY=your_key

# Use Cohere
export MODEL_SOURCE=cohere
export COHERE_API_KEY=your_key

# Use Azure OpenAI
export MODEL_SOURCE=azure_openai
export AZURE_OPENAI_ENDPOINT=https://...
export AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o
```

No code changes required!

## 🛠️ Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Formatting

```bash
ruff format .
ruff check . --fix
```

### Local Development with Hot Reload

```bash
uvicorn src.__main__:main --reload
```

## 📚 Documentation

- [A2A Protocol](https://a2a-protocol.org/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Official A2A Samples](https://github.com/a2aproject/a2a-samples)
- [Frankfurter API](https://www.frankfurter.app/docs/)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built following [official A2A SDK patterns](https://github.com/a2aproject/a2a-samples/tree/main/samples/python/agents/langgraph)
- Refactored from [Azure-Samples/app-service-a2a-travel-agent](https://github.com/Azure-Samples/app-service-a2a-travel-agent)
- Uses [LangGraph](https://langchain-ai.github.io/langgraph/) for agent orchestration
- Powered by [A2A Protocol](https://a2a-protocol.org/) for agent communication

## 🐛 Troubleshooting

### Common Issues

**Import errors after installation**:
```bash
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

**Port already in use**:
```bash
python -m src --port 8080
```

**Azure managed identity not working**:
- Ensure the App Service has a system-assigned managed identity enabled
- Verify the identity has "Cognitive Services OpenAI User" role on the Azure OpenAI resource

## 📞 Support

For issues and questions:
- Open an issue on [GitHub](https://github.com/sreeshnair84/langgraph-travel-agent/issues)
- Check the [walkthrough documentation](docs/walkthrough.md)

---

**Made with ❤️ using LangGraph and A2A Protocol**
# langgraph-a2a-travel-agent
