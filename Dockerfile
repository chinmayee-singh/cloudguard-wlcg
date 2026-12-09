
FROM python:3.13-slim

WORKDIR /app

# Install the project configuration
COPY pyproject.toml .

# Copy application source and runtime assets
COPY src/ ./src/
COPY models/xgboost/ ./models/xgboost/
COPY data/processed/xgboost_baseline_metrics.csv ./data/processed/

# Install project and dependencies
RUN pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "wlcg_fault_lens.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
