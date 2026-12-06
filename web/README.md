# House Purchase Predictor (Next.js + FastAPI)

This app pairs a Next.js (`shadcn/ui`) frontend with a standalone FastAPI inference service (`../src/inference_server.py`) that serves `models/best_model.keras` and `data/preprocessor.joblib`.

## Run Both Services with Docker Compose (Recommended)

From the repository root (`/home/az/house_prices`):

```bash
docker compose up --build
```

- Frontend: [http://localhost:3000](http://localhost:3000)
- Inference API health: [http://localhost:8000/health](http://localhost:8000/health)

Optional environment variables:
- `INFERENCE_API_KEY`: shared secret checked by the FastAPI service (`X-API-Key`) and forwarded by `/api/predict`.
- `WEB_PORT` (default `3000`) / `INFERENCE_PORT` (default `8000`).

The `web` container reaches the `inference` container over the Compose network at `http://inference:8000` and waits until `inference` passes its `/health` check.

## Local Development (Without Docker)

1. **Start the Python inference service** (from the repo root):
   ```bash
   ./venv/bin/uvicorn src.inference_server:app --host 127.0.0.1 --port 8000
   ```

2. **Start the Next.js app** (from `web/`):
   ```bash
   npm run dev
   ```
   Open [http://localhost:3000](http://localhost:3000). By default, `/api/predict` calls `http://127.0.0.1:8000/predict` (override via `INFERENCE_SERVICE_URL`).
