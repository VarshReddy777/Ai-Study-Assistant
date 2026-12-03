# Container for any Docker host (Google Cloud Run, a VPS, Hugging Face Docker Space, ...).
# Build:  docker build -t study-assistant .
# Run:    docker run -p 8501:8501 --env-file .env study-assistant
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/home/app/.cache/huggingface
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/project

# CPU-only PyTorch first: much smaller than the default (CUDA) build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app . .
USER app

# Download the embedding model at build time so the first user does not wait.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

EXPOSE 8501
# Cloud Run / Spaces provide $PORT; default to 8501.
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
