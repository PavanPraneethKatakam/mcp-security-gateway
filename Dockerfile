FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only torch keeps the image small; the gateway runs inference only.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

COPY . .

# Seeds the sandbox, generates the synthetic datasets (seed 42) and trains the Isolation Forest.
# The DistilBERT classifier is not trained in the image: mount app/models (see docker-compose.yml)
# or run `python scripts/train.py --model injection`; without it the rule-based fallback is used.
RUN python scripts/setup.py

EXPOSE 8000 8501
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
