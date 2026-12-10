# NexusMind 后端镜像
FROM python:3.12-slim

WORKDIR /app
ARG PIP_INDEX_URL=https://pypi.org/simple

# 先装依赖（利用 Docker 层缓存）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --index-url "$PIP_INDEX_URL" \
    && pip check
ARG INSTALL_LOCAL_EMBEDDINGS=0
COPY requirements-embedding-local.txt .
RUN if [ "$INSTALL_LOCAL_EMBEDDINGS" = "1" ]; then \
    pip install --no-cache-dir -r requirements-embedding-local.txt --index-url "$PIP_INDEX_URL" && pip check; fi

# Preload the optional tokenizer vocabulary at build time, with a hard time limit.
# When the vocabulary is unavailable the request path estimates locally from UTF-8.
ENV TIKTOKEN_CACHE_DIR=/opt/nexusmind/tokenizer
RUN timeout 30s python -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")' \
    || echo 'Tokenizer preload unavailable; the runtime will use offline estimation.'

# 拷贝业务代码
COPY backend/ ./backend/
COPY scripts/ ./scripts/
COPY cli.py ./
# Runtime/demo data is provisioned into a volume, never copied from a developer.
RUN mkdir -p /app/data
# 拷贝知识库文档（schema 文档等）
COPY docs/ ./docs/

# 容器内访问同一 compose 网络的兄弟容器
ENV PYTHONPATH=/app/backend
ENV OBSERVABILITY_DIR=/app/runtime/observability
ENV FASTEMBED_CACHE_PATH=/app/runtime/embedding_models

EXPOSE 8000

WORKDIR /app/backend

CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
