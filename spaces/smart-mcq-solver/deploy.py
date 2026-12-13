"""Deploy spaces/smart-mcq-solver cleanly to Hugging Face Spaces via HfApi."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

DEFAULT_REPO_ID = "vini-cyberpunk/smart-mcq-solver"
DEFAULT_SPACE_DIR = Path(__file__).resolve().parent
IGNORE_PATTERNS: tuple[str, ...] = (
    "deploy.py",
    "__pycache__/**",
    "**/__pycache__/**",
    "*.pyc",
    "*.pyo",
    ".pytest_cache/**",
    ".DS_Store",
)


def collect_upload_files(space_dir: Path) -> list[Path]:
    """Return sorted file paths under `space_dir` excluding deploy script and caches."""
    if not space_dir.is_dir():
        raise FileNotFoundError(f"Space directory not found: {space_dir}")
    collected: list[Path] = []
    for path in sorted(space_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(space_dir)
        parts = rel.parts
        if rel.name == "deploy.py" or "__pycache__" in parts or ".pytest_cache" in parts:
            continue
        if rel.suffix in {".pyc", ".pyo"} or rel.name == ".DS_Store":
            continue
        collected.append(rel)
    return collected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--space-dir", type=Path, default=DEFAULT_SPACE_DIR)
    parser.add_argument(
        "--hardware",
        type=str,
        default="cpu-basic",
        choices=["cpu-basic", "cpu-upgrade", "t4-small", "zero-a10g"],
    )
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--token", type=str, default=None, help="Optional HF token (defaults to HF_TOKEN env)")
    parser.add_argument("--commit-message", type=str, default="Deploy Smart MCQ Solver Docker Streamlit Space")
    parser.add_argument("--dry-run", action="store_true", help="Print upload plan without contacting HF Hub")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    space_dir = args.space_dir.resolve()
    files = collect_upload_files(space_dir)

    if args.dry_run:
        print(f"[DRY-RUN] Target Space: https://huggingface.co/spaces/{args.repo_id}")
        print(f"[DRY-RUN] SDK: docker | Port: 7860 | Hardware: {args.hardware} | Private: {args.private}")
        print("[DRY-RUN] Files staged for upload:")
        for rel in files:
            print(f"  - {rel}")
        return

    token = args.token or os.getenv("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )
    commit_info = api.upload_folder(
        folder_path=str(space_dir),
        repo_id=args.repo_id,
        repo_type="space",
        commit_message=args.commit_message,
        ignore_patterns=list(IGNORE_PATTERNS),
    )
    try:
        api.request_space_hardware(repo_id=args.repo_id, hardware=args.hardware)
    except Exception as exc:
        print(f"Note: space hardware request skipped or unchanged ({exc}).")
    print(f"Uploaded {len(files)} files to https://huggingface.co/spaces/{args.repo_id} ({commit_info})")


if __name__ == "__main__":
    main()
