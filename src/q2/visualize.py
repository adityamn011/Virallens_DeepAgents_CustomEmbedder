from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import umap


def save_metric_barplot(metrics: dict, output_path: Path, title: str) -> None:
    labels = list(metrics.keys())
    values = list(metrics.values())
    plt.figure(figsize=(8, 4))
    sns.barplot(x=labels, y=values)
    plt.xticks(rotation=30, ha="right")
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_umap_scatter(embeddings: np.ndarray, output_path: Path, title: str) -> None:
    reducer = umap.UMAP(random_state=42)
    proj = reducer.fit_transform(embeddings)
    plt.figure(figsize=(6, 5))
    plt.scatter(proj[:, 0], proj[:, 1], s=20)
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()
