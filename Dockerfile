FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .
# Baked in so that a container starts without reaching out to a model host.
ENV FASTEMBED_CACHE_PATH=/models
RUN python -c "from footnote.config import Settings; from footnote.embeddings import OnnxEncoder; \
s = Settings(); e = OnnxEncoder(s.embedding_model, s.rerank_model); e.query('x'); e.rerank('x', ['y'])"
COPY evals/fixtures/corpus.jsonl ./sample/corpus.jsonl
COPY --from=web /web/dist ./web/dist
USER app
EXPOSE 8080
CMD ["footnote", "serve", "--host", "0.0.0.0"]
