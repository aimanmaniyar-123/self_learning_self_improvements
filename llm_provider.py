from langchain_groq import ChatGroq
from config import get_settings
import os


def get_llm():
    """
    Get LLM instance using Groq API
    
    Returns:
        ChatGroq instance configured with API key and model
    """
    settings = get_settings()
    
    # Validate API key
    groq_api_key = settings.GROQ_API_KEY or os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Please set it in .env file or environment variables."
        )
    
    # Initialize Groq Chat model
    llm = ChatGroq(
        api_key=groq_api_key,
        model=settings.GROQ_MODEL,
        temperature=settings.AGENT_TEMPERATURE,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )
    
    return llm


def get_streaming_llm():
    """Get LLM with streaming enabled"""
    settings = get_settings()
    
    groq_api_key = settings.GROQ_API_KEY or os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found.")
    
    llm = ChatGroq(
        api_key=groq_api_key,
        model=settings.GROQ_MODEL,
        temperature=settings.AGENT_TEMPERATURE,
        streaming=True,
        max_retries=2,
    )
    
    return llm