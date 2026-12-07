"""Find the highest-scoring passages using normalized embeddings."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from .index import load_encoder
from .ingest import DEFAULT_INDEX


class Retriever:
    def __init__(self, index_path=DEFAULT_INDEX):
        import faiss
        import numpy as np

        with ZipFile(index_path) as package:
            manifest = json.loads(package.read("manifest.json"))
            binary = np.frombuffer(package.read("vectors.faiss"), dtype=np.uint8)
            self.index = faiss.deserialize_index(binary)
        self.chunks = manifest["chunks"]
        if self.index.ntotal != len(self.chunks):
            raise ValueError("Index and chunk metadata disagree. Rebuild the index.")
        self.encoder = load_encoder(manifest["embedding_model"])

    def search(self, question, top_k=5):
        import numpy as np

        question = question.strip()
        if not question or top_k < 1:
            raise ValueError("Provide a question and a positive top-k value.")
        vector = self.encoder.encode([question], normalize_embeddings=True)
        scores, rows = self.index.search(
            np.ascontiguousarray(vector, dtype=np.float32), min(top_k, len(self.chunks))
        )
        return [
            {**self.chunks[int(row)], "id": f"S{rank}", "score": float(score)}
            for rank, (row, score) in enumerate(zip(rows[0], scores[0]), start=1)
            if row >= 0
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    if not args.index.is_file():
        parser.exit(1, "The index is missing. Run python -m src.index first.\n")
    for hit in Retriever(args.index).search(args.question, args.top_k):
        print(f'[{hit["id"]}] {hit["chunk_id"]} (similarity {hit["score"]:.3f})')
        print(hit["text"], end="\n\n")


if __name__ == "__main__":
    main()
