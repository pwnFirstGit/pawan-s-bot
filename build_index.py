"""
Build the search index ONCE, before deployment.

    python build_index.py
    python build_index.py --data data/mydata.txt --out index_data

This writes:
    index_data/chunks.json   - chunks + metadata (no embeddings)
    index_data/faiss.index   - FAISS vector index

main.py only LOADS these files at startup. It does not rebuild them
on every request, which is what keeps the deployed chatbot fast.
"""
import argparse
import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from chunker import chunk_file

EMBEDDING_MODEL = "all-miniLM-L6-v2"


def main()->None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",default="data/mydata.txt")
    parser.add_argument("--out", default="index_data")
    args = parser.parse_args()

    chunks = chunk_file(args.data)
    if not chunks:
        raise SystemExit(f"No chunks found in {args.data}. Check the TITLE / --- format.")

    print(f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL} ...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(
        [c["search_text"] for c in chunks], convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    os.makedirs( args.out, exist_ok=True)
    faiss.write_index(index, os.path.join(args.out, "faiss.index"))
    with open(os.path.join(args.out, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(chunks)} chunks to {args.out}/")
    for chunk in chunks:
        print(f" [{chunk['id']}] {chunk['title']} (~{chunk['tokens_approx']} tokens)")


if __name__ == "__main__":
    main()