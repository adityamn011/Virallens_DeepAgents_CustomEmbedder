Virallens AI Engineer Assignment

Backend-only implementation of:
- **Q1**: Multi-agent RAG orchestration using LangChain + LangGraph + DeepAgents-style coordination.
- **Q2**: Domain-specific embedder workflow with baseline comparison, clustering metrics, and visual outputs.

Project Structure

- `src/app/main.py` - sample main entrypoint with required function calls for Q1/Q2.
- `src/q1/` - multi-agent RAG pipeline modules.
- `src/q2/` - preprocessing, training, embedding, clustering, and visualization modules.
- `notebooks/q2_research.ipynb` - notebook walkthrough of Q2 flow.
- `docs/q2_summary.md` - short findings summary.
- `docs/resources_dump.md` - raw references/resources used.
- `data/` - provided PDF corpus.

Q1: Agent Roles

- **RetrieverAgent**: Pulls top-k chunks from local vector index.
- **AnalystAgent**: Builds grounded draft response from retrieved context.
- **VerifierAgent**: Validates grounding and improves citation quality.
- **DeepAgentsCoordinator**: Captures a DeepAgents-style execution trace for the orchestration path.

Q1: LangGraph Flow + DeepAgents Flow

1. PDF files are loaded and chunked via recursive chunking with overlap.
2. Chunks are embedded and indexed in FAISS.
3. LangGraph state machine executes:
   - `retrieve -> analyze -> verify`
4. Coordinator tracks completion metadata for the agent sequence.

Q1: Approach

- Used legal-document-appropriate chunking (`chunk_size=900`, `chunk_overlap=180`) to preserve references.
- Applied Groq chat model through a dedicated wrapper with exponential backoff retries.
- Kept retrieval local and deterministic with FAISS for reproducible behavior.

Q2: Approach

1. Load and normalize text from provided PDFs.
2. Build training units from the corpus.
3. Fine-tune a lightweight domain embedder.
4. Compare against baseline `all-MiniLM-L6-v2`.
5. Evaluate with:
   - neighbor similarity consistency
   - silhouette score
   - Davies-Bouldin index
   - Calinski-Harabasz score
6. Save 3-5 artifacts under `artifacts/q2/`:
   - `metrics.json`
   - `custom_metrics.png`
   - `baseline_metrics.png`
   - `custom_umap.png`
   - `baseline_umap.png`

Local Setup

1. Create environment and install dependencies:
   - `python -m venv .venv`
   - `.venv\\Scripts\\activate.ps1` (Windows)
   - `pip install -r requirements.txt`
2. Set environment values:
   - Copy `.env.example` to `.env`
   - Add `GROQ_API_KEY`

Run

- Run both tasks:
  - `python -m src.app.main --task all`
- Run only Q1:
  - `python -m src.app.main --task q1 --query "What are the strongest arguments in the corpus?"`
- Run only Q2:
  - `python -m src.app.main --task q2`

Docker

Build:
- `docker build -t virallens-assignment .`

Run:
- `docker run --rm -e GROQ_API_KEY=<YOUR_KEY> virallens-assignment`

'docker run --rm virallens-assignment python -m src.app.main --task q2'
'docker run --rm -e GROQ_API_KEY=<YOUR_KEY> virallens-assignment python -m src.app.main --task q1'