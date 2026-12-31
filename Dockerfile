# Une seule image pour l'interface, l'API, le serveur MCP et le bot (voir docker-compose.yml)
FROM python:3.13-slim

WORKDIR /app

# PyTorch CPU d'abord : la version par défaut sous Linux embarque plusieurs Go de bibliothèques CUDA
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY maintidoc maintidoc
COPY scripts scripts
COPY docker docker
COPY .streamlit .streamlit
COPY app.py .

# utilisateur sans privilèges ; ces dossiers reçoivent des volumes
RUN useradd --create-home --uid 1000 app \
    && mkdir -p data/images data/pdfs /photos /home/app/.cache/huggingface \
    && chown -R app:app data /photos /home/app/.cache
USER app
ENV PYTHONUNBUFFERED=1 PHOTO_DIR=/photos
