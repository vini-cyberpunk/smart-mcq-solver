"""Script entrypoint to build Wikipedia KB and Hybrid FAISS+BM25 index."""

import typer

from mcq_rag.cli import build_index

if __name__ == "__main__":
    typer.run(build_index)
