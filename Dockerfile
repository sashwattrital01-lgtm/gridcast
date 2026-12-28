FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    apt-get clean && useradd --create-home --uid 10001 gridcast
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY src ./src
RUN uv sync --frozen --no-dev --no-cache
COPY artifacts ./artifacts
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY app_pages ./app_pages
COPY streamlit_app.py ./
USER gridcast
EXPOSE 8000 8501
CMD ["uvicorn", "gridcast.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
