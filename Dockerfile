# The Rocca engine API, for any container host (Railway, Render, Fly, Cloud Run...).
#   docker build -t rocca-engine .
#   docker run -p 8000:8000 --env-file .env -v rocca-data:/app/data rocca-engine
# Mount a volume on /app/data: the price file lives there and must survive restarts.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    ROCCA_PRICES_PATH=/app/data/prices.csv

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api ./api
COPY engine ./engine
COPY samples ./samples

# Not root: the app only needs to write the price file.
RUN useradd --create-home rocca && mkdir -p /app/data && chown rocca /app/data
USER rocca

EXPOSE 8000
# No --reload in production. The host sets PORT; ROCCA_ENGINE_API_KEY must be set (see README).
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --no-server-header"]
