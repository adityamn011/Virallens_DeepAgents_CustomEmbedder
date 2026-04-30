import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.q2.cluster_eval import evaluate_embeddings, neighbor_consistency
from src.q2.preprocess import load_corpus_texts, make_training_units
from src.q2.train_embedder import train_domain_embedder
from src.q2.visualize import save_metric_barplot, save_umap_scatter


def run_q2_pipeline(project_root: Path) -> dict:
    data_dir = project_root / "data"
    artifacts = project_root / "artifacts" / "q2"
    artifacts.mkdir(parents=True, exist_ok=True)

    texts = load_corpus_texts(data_dir)
    units = make_training_units(texts)

    custom_model_dir = artifacts / "domain_embedder"
    custom_model = train_domain_embedder(units, custom_model_dir)
    baseline_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    sample_units = units[: min(120, len(units))]
    custom_emb = np.asarray(custom_model.encode(sample_units))
    base_emb = np.asarray(baseline_model.encode(sample_units))

    custom_metrics = evaluate_embeddings(custom_emb)
    base_metrics = evaluate_embeddings(base_emb)
    custom_metrics["neighbor_consistency"] = neighbor_consistency(custom_emb)
    base_metrics["neighbor_consistency"] = neighbor_consistency(base_emb)

    save_metric_barplot(custom_metrics, artifacts / "custom_metrics.png", "Custom Embedder Metrics")
    save_metric_barplot(base_metrics, artifacts / "baseline_metrics.png", "Baseline Metrics")
    save_umap_scatter(custom_emb, artifacts / "custom_umap.png", "Custom Embedder UMAP")
    save_umap_scatter(base_emb, artifacts / "baseline_umap.png", "Baseline UMAP")

    report = {"custom_metrics": custom_metrics, "baseline_metrics": base_metrics}
    with open(artifacts / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
