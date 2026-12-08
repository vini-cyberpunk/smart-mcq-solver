"""Script entrypoint for reproducible RAG evaluation."""

import typer

from mcq_rag.cli import evaluate

if __name__ == "__main__":
    typer.run(evaluate)
