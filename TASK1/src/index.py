"""Build a persistent FAISS index from the source documents."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from .ingest import DEFAULT_DATA, DEFAULT_INDEX, build_chunks, load_documents

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_encoder(model_name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def build_index(source, output, model_name, chunk_size, overlap):
    import faiss
    import numpy as np

    documents = list(load_documents(source))
    if not documents:
        raise ValueError(f"No corpus documents found in {source}. Add the dataset ZIP or extracted text files.")
    chunks = list(build_chunks(documents, chunk_size, overlap))
    encoder = load_encoder(model_name)
    vectors = encoder.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as package:
            package.writestr("vectors.faiss", faiss.serialize_index(index).tobytes())
            package.writestr(
                "manifest.json",
                json.dumps(
                    {"embedding_model": model_name, "chunk_size": chunk_size, "overlap": overlap, "chunks": chunks},
                    ensure_ascii=False,
                ),
            )
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)
    return len(documents), len(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--model", default=EMBEDDING_MODEL)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=120)
    args = parser.parse_args()
    try:
        documents, chunks = build_index(args.source, args.output, args.model, args.chunk_size, args.overlap)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Indexed {chunks} chunks from {documents} documents in {args.output}")


if __name__ == "__main__":
    main()
