import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from src.q1.agents import AnalystAgent, VerifierAgent
from src.q1.deepagents_flow import DeepAgentsCoordinator
from src.q1.graph import build_rag_graph
from src.q1.llm import GroqClient
from src.q1.retrieval import build_vector_store, load_and_chunk_documents
from src.q2.run_q2 import run_q2_pipeline


def run_q1_query(project_root: Path, query: str) -> dict:
    data_dir = project_root / "data"
    chunks = load_and_chunk_documents(data_dir)
    store = build_vector_store(chunks)
    llm = GroqClient()
    graph = build_rag_graph(store, AnalystAgent(llm), VerifierAgent(llm))
    state = graph.invoke({"query": query})

    deep_flow = DeepAgentsCoordinator().run(
        query=query,
        chunks=state.get("retrieved_chunks", []),
        draft=state.get("draft_answer", ""),
        final_answer=state.get("final_answer", ""),
    )

    return {
        "answer": state.get("final_answer", ""),
        "citations": state.get("citations", []),
        "deepagents_trace": deep_flow,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Virallens assignment runner")
    parser.add_argument("--task", choices=["q1", "q2", "all"], default="all")
    parser.add_argument("--query", default="Summarize the key arguments from these legal briefs.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    result = {}

    if args.task in ("q1", "all"):
        result["q1"] = run_q1_query(project_root, args.query)

    if args.task in ("q2", "all"):
        result["q2"] = run_q2_pipeline(project_root)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
