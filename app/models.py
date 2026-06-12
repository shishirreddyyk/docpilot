"""Factory functions that return the chat model and embedding model.

One code path supports four backends - flip PROVIDER in .env:
  openai  - OpenAI API (needs billing)
  azure   - Azure OpenAI
  ollama  - fully local models, free, no API key
  gemini  - Google Gemini free tier, free API key

temperature=0 keeps RAG answers grounded and repeatable.
"""
from app.config import settings


def get_chat_model():
    p = settings.provider

    if p == "azure":
        from langchain_openai import AzureChatOpenAI
        return AzureChatOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.openai_api_version,
            azure_deployment=settings.azure_chat_deployment,
            temperature=0,
        )

    if p == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=settings.ollama_chat_model, temperature=0)

    if p == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=settings.google_api_key,
            temperature=0,
        )

    # default: openai
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        api_key=settings.openai_api_key,
        model=settings.chat_model,
        temperature=0,
    )


def get_embeddings():
    p = settings.provider

    if p == "azure":
        from langchain_openai import AzureOpenAIEmbeddings
        return AzureOpenAIEmbeddings(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.openai_api_version,
            azure_deployment=settings.azure_embed_deployment,
        )

    if p == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=settings.ollama_embed_model)

    if p == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embed_model,
            google_api_key=settings.google_api_key,
        )

    # default: openai
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(
        api_key=settings.openai_api_key,
        model=settings.embed_model,
    )
