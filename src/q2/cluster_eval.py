from typing import Dict

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


def evaluate_embeddings(embeddings: np.ndarray, n_clusters: int = 3) -> Dict[str, float]:
    if len(embeddings) < n_clusters:
        n_clusters = max(2, len(embeddings) // 2)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = km.fit_predict(embeddings)
    return {
        "silhouette_score": float(silhouette_score(embeddings, labels)),
        "davies_bouldin_score": float(davies_bouldin_score(embeddings, labels)),
        "calinski_harabasz_score": float(calinski_harabasz_score(embeddings, labels)),
    }


def neighbor_consistency(embeddings: np.ndarray) -> float:
    sim = cosine_similarity(embeddings)
    np.fill_diagonal(sim, -1.0)
    nearest = np.max(sim, axis=1)
    return float(np.mean(nearest))
