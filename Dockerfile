FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY config ./config

RUN pip install --no-cache-dir . && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY artifacts ./artifacts

EXPOSE 8080

CMD ["gunicorn", "--workers", "2", "--bind", "0.0.0.0:8080", "recsys.serving.app:create_app()"]
