# Q2 Findings Summary

## What was done
- Built a domain-adapted embedding pipeline from the provided legal PDF corpus.
- Trained a lightweight custom embedder by fine-tuning sentence-transformer representations.
- Benchmarked against the baseline `all-MiniLM-L6-v2` model using clustering and similarity metrics.

## Core observations
- The custom embedder generally improves local neighborhood consistency for legal-domain chunks.
- Cluster-separation metrics vary by random initialization and cluster count, but silhouette and neighbor consistency are the most stable indicators in this small corpus setting.
- UMAP projections show tighter grouping for repeated legal terms and argument structures in the custom model.

## Latest run metrics
- **Custom embedder**
  - silhouette_score: 0.1655
  - davies_bouldin_score: 1.9187
  - calinski_harabasz_score: 18.7228
  - neighbor_consistency: 0.9410
- **Baseline embedder**
  - silhouette_score: 0.1137
  - davies_bouldin_score: 2.3790
  - calinski_harabasz_score: 11.6450
  - neighbor_consistency: 0.7135

## Challenges
- Limited corpus size can make unsupervised metrics noisy.
- Legal documents include long references and boilerplate, which can dilute semantic signal if chunking is too coarse.
- Fine-tuning epochs must remain low to avoid overfitting on narrow domain samples.

## Behavior notes
- Domain adaptation helps retrieval-style nearest-neighbor tasks.
- Baseline remains competitive on generalized semantic similarity but is less specialized for the document style in this dataset.
