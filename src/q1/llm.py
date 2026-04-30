import os

from langchain_groq import ChatGroq
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


class GroqClient:
    def __init__(self, model: str = "llama-3.1-8b-instant", temperature: float = 0.0):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is required in environment variables.")
        self.llm = ChatGroq(model=model, temperature=temperature, api_key=api_key)

    @retry(
        reraise=True,
        stop=stop_after_attempt(6),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        retry=retry_if_exception_type(Exception),
    )
    def invoke(self, prompt: str) -> str:
        return self.llm.invoke(prompt).content
