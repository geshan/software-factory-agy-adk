# Sample Items API (`sample_apps/items`)

A tiny in-memory FastAPI service and pure-Python service module (`service.py`) bundled under `sample_apps/items/` as the default target app for the Software Factory workshop. No external database is required.

## Prerequisites

Run `uv sync` once from the repository root (`/path/to/software-factory-agy-adk`):

```bash
uv sync
```

## Run the API Server

From the repository root, start the FastAPI server with `uvicorn` (using port `8080` so it does not collide with `adk web` on port `8000`):

```bash
uv run uvicorn sample_apps.items.main:app --reload --port 8080
```

In Google Cloud Shell, use **Web Preview -> Change port -> 8080** to view the app or interactive docs.

- Health check: `http://localhost:8080/health`
- Interactive Swagger UI: `http://localhost:8080/docs`

## Try the Endpoints

```bash
# 1. Health check
curl http://localhost:8080/health

# 2. Create an item
curl -X POST http://localhost:8080/items \
  -H "Content-Type: application/json" \
  -d '{"title": "Write demo tests", "description": "Cover edge cases", "status": "todo"}'

# 3. List all items (or filter by status: todo, in_progress, done)
curl http://localhost:8080/items
curl "http://localhost:8080/items?status=todo"

# 4. Update an item
curl -X PATCH http://localhost:8080/items/1 \
  -H "Content-Type: application/json" \
  -d '{"status": "in_progress"}'
```

## Run Tests

From the repository root (runs only the `items` tests, not the factory tests):

```bash
uv run pytest sample_apps/items/tests -v
```

Or from inside `sample_apps/items/`:

```bash
uv run pytest tests -v
```
