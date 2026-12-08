"""Script entrypoint to run batch MCQ predictions."""

import typer

from mcq_rag.cli import predict

if __name__ == "__main__":
    typer.run(predict)
