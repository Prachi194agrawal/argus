# Argus app image: CLI + trace viewer. Runs are mounted read-only by docker-compose.yml.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml README.md LICENSE ./
COPY argus ./argus
COPY configs ./configs
COPY data ./data
RUN pip install --no-cache-dir . && useradd --create-home argus
USER argus
EXPOSE 8000
CMD ["argus", "serve", "--host", "0.0.0.0", "--runs-dir", "/data/runs"]
