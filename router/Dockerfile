FROM python:3.15-slim

WORKDIR /app

# Install deps in a single layer (no pip cache, no extra files)
RUN pip install --no-cache-dir fastapi "pydantic>=2.0,<3.0" uvicorn httpx pyyaml python-multipart asyncpg "langfuse>=5.3.0,<6" redis aiofiles jinja2 orjson "nemo-switchyard>=0.4.0,<0.5"

# Copy all source in one layer — removes dead config COPY (volume-mounted at runtime)
COPY main.py circuit_breaker.py model_sync.py model_metadata.py sticky_qfn.py switchyard_engine.py aa_scores.json free_models_roster.json /app/
COPY static/ /app/static/
COPY templates/ /app/templates/

EXPOSE 5000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "5000"]
