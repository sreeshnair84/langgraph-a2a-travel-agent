"""LLM provider abstraction following official A2A SDK patterns.

This module provides a centralized way to initialize LangChain LLM models
based on environment configuration. Supports:
- Google Gemini (default)
- Cohere (via OpenAI-compatible API)
- Azure OpenAI
"""

import os
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import AzureChatOpenAI, ChatOpenAI


def get_llm_model() -> BaseChatModel:
    """Get LangChain LLM model based on MODEL_SOURCE environment variable.
    
    Returns:
        BaseChatModel: Configured LangChain chat model
        
    Raises:
        ValueError: If MODEL_SOURCE is invalid or required env vars are missing
    """
    model_source = os.getenv('MODEL_SOURCE', 'google').lower()
    
    if model_source == 'google':
        return _get_google_gemini_model()
    elif model_source == 'cohere':
        return _get_cohere_model()
    elif model_source == 'azure_openai':
        return _get_azure_openai_model()
    else:
        raise ValueError(
            f"Invalid MODEL_SOURCE: {model_source}. "
            f"Must be one of: google, cohere, azure_openai"
        )


def _get_google_gemini_model() -> ChatGoogleGenerativeAI:
    """Get Google Gemini model (default).
    
    Returns:
        ChatGoogleGenerativeAI: Configured Gemini model
        
    Raises:
        ValueError: If GOOGLE_API_KEY is not set
    """
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is required")
    
    model_name = os.getenv('GOOGLE_MODEL', 'gemini-2.0-flash-exp')
    
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0
    )


def _get_cohere_model() -> ChatOpenAI:
    """Get Cohere model via OpenAI-compatible API.
    
    Returns:
        ChatOpenAI: Configured Cohere model
        
    Raises:
        ValueError: If COHERE_API_KEY is not set
    """
    api_key = os.getenv('COHERE_API_KEY')
    if not api_key:
        raise ValueError("COHERE_API_KEY environment variable is required")
    
    model_name = os.getenv('COHERE_MODEL', 'command-a-03-2025')
    base_url = os.getenv('COHERE_BASE_URL', 'https://api.cohere.ai/v1')
    
    return ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base=base_url,
        temperature=0
    )


def _get_azure_openai_model() -> AzureChatOpenAI:
    """Get Azure OpenAI model.
    
    Returns:
        AzureChatOpenAI: Configured Azure OpenAI model
        
    Raises:
        ValueError: If required Azure OpenAI env vars are not set
    """
    endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
    deployment = os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME')
    api_version = os.getenv('AZURE_OPENAI_API_VERSION', '2024-02-15-preview')
    api_key = os.getenv('AZURE_OPENAI_API_KEY')
    
    if not endpoint:
        raise ValueError("AZURE_OPENAI_ENDPOINT environment variable is required")
    if not deployment:
        raise ValueError("AZURE_OPENAI_DEPLOYMENT_NAME environment variable is required")
    
    # Support both API key and managed identity
    if api_key:
        return AzureChatOpenAI(
            azure_endpoint=endpoint,
            azure_deployment=deployment,
            api_version=api_version,
            api_key=api_key,
            temperature=0
        )
    else:
        # Use managed identity
        from azure.identity import DefaultAzureCredential
        
        credential = DefaultAzureCredential()
        return AzureChatOpenAI(
            azure_endpoint=endpoint,
            azure_deployment=deployment,
            api_version=api_version,
            azure_ad_token_provider=credential,
            temperature=0
        )
