from typing import List

from src.q1.llm import GroqClient


class RetrieverAgent:
    role = "retriever"

    def run(self, chunks: List[dict]) -> List[dict]:
        return chunks


class AnalystAgent:
    role = "analyst"

    def __init__(self, llm: GroqClient):
        self.llm = llm

    def run(self, query: str, chunks: List[dict]) -> str:
        context = "\n\n".join(
            [f"[{c['source']} p{c['page']}] {c['content'][:800]}" for c in chunks]
        )
        prompt = (
            "You are a legal research analyst. "
            "Answer the user query strictly using the context. "
            "If evidence is insufficient, say so.\n\n"
            f"Query:\n{query}\n\nContext:\n{context}\n\nDraft answer:"
        )
        return self.llm.invoke(prompt)


class VerifierAgent:
    role = "verifier"

    def __init__(self, llm: GroqClient):
        self.llm = llm

    def run(self, query: str, draft_answer: str, chunks: List[dict]) -> str:
        source_list = "\n".join([f"- {c['source']} p{c['page']}" for c in chunks])
        prompt = (
            "You are a grounding verifier. Improve the answer for factual grounding and add citations "
            "in format [source page]. Do not invent sources.\n\n"
            f"Query:\n{query}\n\nDraft answer:\n{draft_answer}\n\n"
            f"Available sources:\n{source_list}\n\nFinal answer:"
        )
        return self.llm.invoke(prompt)
