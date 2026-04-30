from typing import Any, Dict

from langgraph.graph import END, START, StateGraph

from src.q1.agents import AnalystAgent, RetrieverAgent, VerifierAgent
from src.q1.retrieval import retrieve_top_k
from src.q1.types import RAGState


def build_rag_graph(vector_store: Any, analyst: AnalystAgent, verifier: VerifierAgent):
    retriever = RetrieverAgent()
    graph = StateGraph(RAGState)

    def retrieve_node(state: RAGState) -> Dict:
        chunks = retrieve_top_k(vector_store, state["query"], k=5)
        return {"retrieved_chunks": retriever.run(chunks)}

    def analyze_node(state: RAGState) -> Dict:
        draft = analyst.run(state["query"], state["retrieved_chunks"])
        return {"draft_answer": draft}

    def verify_node(state: RAGState) -> Dict:
        final = verifier.run(state["query"], state["draft_answer"], state["retrieved_chunks"])
        citations = list(
            {
                f"{c['source']}:{c['page']}"
                for c in state.get("retrieved_chunks", [])
                if c.get("source")
            }
        )
        return {"final_answer": final, "citations": citations}

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("verify", verify_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "analyze")
    graph.add_edge("analyze", "verify")
    graph.add_edge("verify", END)
    return graph.compile()
