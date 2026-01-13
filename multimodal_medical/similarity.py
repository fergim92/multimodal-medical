"""Image similarity search using embeddings."""

import random
from typing import Optional


class MedicalImageSimilarity:
    """Similarity search for medical images using embeddings."""

    def __init__(self):
        self.image_database: list[dict] = []

    def add_image(
        self,
        image_id: str,
        embedding: Optional[list[float]] = None,
        metadata: dict = None
    ) -> None:
        """Add image to the database."""
        if embedding is None:
            embedding = self._placeholder_embedding()

        self.image_database.append({
            "image_id": image_id,
            "embedding": embedding,
            "metadata": metadata or {}
        })

    def find_similar(
        self,
        query_embedding: list[float],
        top_k: int = 5
    ) -> list[dict]:
        """Find similar images."""
        results = []

        for item in self.image_database:
            similarity = self._cosine_similarity(query_embedding, item["embedding"])
            results.append({
                "image_id": item["image_id"],
                "similarity": similarity,
                "metadata": item["metadata"]
            })

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        """Compute cosine similarity."""
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x ** 2 for x in a) ** 0.5
        norm_b = sum(x ** 2 for x in b) ** 0.5

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def _placeholder_embedding(self, dim: int = 512) -> list[float]:
        """Generate placeholder embedding for demo."""
        random.seed(42)
        return [random.gauss(0, 1) for _ in range(dim)]
