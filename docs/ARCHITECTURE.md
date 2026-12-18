# Architecture

- `backend/core` contains all behaviour and has no web-framework dependency. `AppContext` ties together the registry
  (`registry.py`), the prediction log (`monitoring.py`) and settings (`config.py`).
- `backend/api` is a thin FastAPI layer: Pydantic request models, an admin-key dependency, routes that call `AppContext`
  and the lifecycle modules, and exception handlers that turn `NexusError` subclasses into JSON with the right status.
- Registry state is one JSON file (`registry.json`) written atomically; model artifacts live in `versions/vN/` and are
  never deleted. A lock serialises lifecycle changes inside one process.
- Retraining (`retraining.py`) only creates candidates. Evaluation (`evaluation.py`) decides, using validation metrics.
  Promotion backs up registry state, activates, smoke-tests, and restores on any failure.
- The dashboard uses only the real endpoints; it holds no data of its own.
