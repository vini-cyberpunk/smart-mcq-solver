.PHONY: install dev test lint typecheck qa audit-data build-index evaluate evaluate-oof ensemble-oof serve clean

UV := uv

install:
	$(UV) sync

dev:
	$(UV) sync --extra dev

test:
	$(UV) run pytest tests/ -m "not slow"

test-all:
	$(UV) run pytest tests/

lint:
	$(UV) run ruff check src tests scripts spaces/smart-mcq-solver

format:
	$(UV) run ruff format src tests scripts spaces/smart-mcq-solver

typecheck:
	$(UV) run mypy src spaces/smart-mcq-solver/rag_engine.py spaces/smart-mcq-solver/model_engine.py spaces/smart-mcq-solver/deploy.py spaces/smart-mcq-solver/app.py

qa: lint typecheck test

audit-data:
	$(UV) run python scripts/audit_dataset.py

build-index:
	$(UV) run python scripts/build_index.py

evaluate:
	$(UV) run python scripts/run_eval.py

evaluate-oof:
	$(UV) run python scripts/evaluate.py

ensemble-oof:
	$(UV) run python scripts/ensemble_oof.py --preset 4family

serve:
	$(UV) run uvicorn mcq_rag.api.app:create_app --factory --host 0.0.0.0 --port 8000

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
