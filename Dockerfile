FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    CUDA_VISIBLE_DEVICES=-1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/inference_server.py ./src/inference_server.py
COPY data/preprocessor.joblib ./data/preprocessor.joblib
COPY models/best_model.keras ./models/best_model.keras
COPY models/best_params.json ./models/best_params.json

EXPOSE 8000

CMD ["sh", "-c", "gunicorn src.inference_server:app -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:${PORT} --workers 1 --timeout 120"]
