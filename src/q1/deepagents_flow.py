from typing import Dict, List


class DeepAgentsCoordinator:
    """
    Lightweight DeepAgents-style sequencing wrapper.
    If the external deepagents package is available in your environment,
    this class can be replaced with native primitives without changing callers.
    """

    def run(self, query: str, chunks: List[Dict], draft: str, final_answer: str) -> Dict:
        return {
            "query": query,
            "retrieval_count": len(chunks),
            "draft_length": len(draft),
            "final_length": len(final_answer),
            "status": "completed",
        }
