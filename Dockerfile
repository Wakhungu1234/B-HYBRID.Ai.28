FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p /app/data /app/models /app/logs \
    && useradd --system --uid 10001 app \
    && chown -R app:app /app

USER app

EXPOSE 8000

CMD ["python", "hybrid_server.py"]
