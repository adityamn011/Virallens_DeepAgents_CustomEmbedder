from pathlib import Path
from typing import List

from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader


def train_domain_embedder(
    units: List[str],
    output_dir: Path,
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    epochs: int = 1,
) -> SentenceTransformer:
    model = SentenceTransformer(base_model)

    examples = []
    for i in range(0, len(units) - 1, 2):
        examples.append(InputExample(texts=[units[i], units[i + 1]], label=1.0))
    if not examples:
        raise ValueError("Not enough text units to train embedder.")

    train_loader = DataLoader(examples, shuffle=True, batch_size=8)
    train_loss = losses.CosineSimilarityLoss(model)
    model.fit(train_objectives=[(train_loader, train_loss)], epochs=epochs, warmup_steps=10)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(output_dir))
    return model
