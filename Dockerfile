# Web demo of the agent (app/). Built for Hugging Face Spaces (Docker SDK),
# also runs anywhere Docker does:  docker build -t case-agent . && docker run -p 7860:7860 --env-file .env case-agent
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Spaces run the container as user 1000; the app writes its cache to data/
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements-app.txt .
RUN pip install --no-cache-dir --user -r requirements-app.txt

COPY --chown=user src/ src/
COPY --chown=user app/ app/

# Download the Sentence-BERT model and the dataset at build time,
# so the container starts without fetching ~1 GB on every cold start
RUN python -c "from sentence_transformers import SentenceTransformer; \
from src.config import HF_CACHE_DIR; from src.eda.semantic import MODEL_NAME; \
from src.data.loading import load_weni_eval; \
SentenceTransformer(MODEL_NAME, cache_folder=str(HF_CACHE_DIR / 'models')); load_weni_eval()"

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
