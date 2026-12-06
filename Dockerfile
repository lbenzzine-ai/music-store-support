# Python 3.12 only: 3.13 removed the audioop module that Gradio depends on.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Runs as a normal user, not root.
RUN useradd --create-home appuser && mkdir -p data trace_viewer/sessions && chown -R appuser /app
USER appuser

EXPOSE 7860
CMD ["python", "app.py"]
