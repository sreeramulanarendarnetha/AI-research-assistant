"""
Thin wrapper around the chat LLM so the rest of the RAG module doesn't need
to know which provider is configured. Picks Gemini (via langchain-google-genai)
when GOOGLE_API_KEY is set, else OpenAI (via langchain-openai) when
OPENAI_API_KEY is set. Every caller (qa_chain, summarizer, comparator) goes
through get_llm() and uses only the shared LangChain `.invoke(...).content`
interface, so this is the single place that needs to know about providers.

To run fully offline/local instead, swap either branch below for
`langchain_community.chat_models.ChatOllama` pointed at a local model.
"""
from config.settings import settings


def get_llm(temperature: float = 0.0):
    if settings.google_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            temperature=temperature,
            google_api_key=settings.google_api_key,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        temperature=temperature,
        api_key=settings.openai_api_key or None,
    )
