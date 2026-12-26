FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

ENTRYPOINT ["atlasgraph"]
CMD ["run", "Production agentic AI architectures"]
