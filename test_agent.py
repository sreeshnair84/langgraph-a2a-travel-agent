"""Simple test script to verify the agent is working."""
import asyncio
import os
from dotenv import load_dotenv

# Load environment
load_dotenv()

# Test imports
try:
    from src.agents.travel_agent import TravelAgent
    print("✓ TravelAgent imported successfully")
except Exception as e:
    print(f"✗ Failed to import TravelAgent: {e}")
    exit(1)

# Test LLM provider
try:
    from src.llm.provider import get_llm_model
    model = get_llm_model()
    print(f"✓ LLM model initialized: {type(model).__name__}")
    print(f"  Model source: {os.getenv('MODEL_SOURCE', 'google')}")
except Exception as e:
    print(f"✗ Failed to initialize LLM: {e}")
    exit(1)

# Test agent initialization
try:
    agent = TravelAgent()
    print("✓ TravelAgent initialized successfully")
except Exception as e:
    print(f"✗ Failed to initialize agent: {e}")
    exit(1)

# Test agent streaming
async def test_agent():
    try:
        print("\nTesting agent with query: 'What is 100 USD in EUR?'")
        responses = []
        async for response in agent.stream("What is 100 USD in EUR?", "test-context-001"):
            responses.append(response)
            print(f"  Response: {response}")
        
        print(f"\n✓ Agent responded with {len(responses)} messages")
        return True
    except Exception as e:
        print(f"\n✗ Agent test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

# Run test
if __name__ == "__main__":
    print("\n" + "="*60)
    print("LangGraph Travel Agent - Quick Test")
    print("="*60 + "\n")
    
    success = asyncio.run(test_agent())
    
    print("\n" + "="*60)
    if success:
        print("✓ All tests passed!")
    else:
        print("✗ Tests failed - check error messages above")
    print("="*60)
