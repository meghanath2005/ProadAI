FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-nlp.txt ./
RUN pip install --no-cache-dir 'torch>=2.8,<3' --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-nlp.txt
COPY src src
COPY dashboard dashboard
COPY configs configs
COPY .streamlit .streamlit
RUN useradd --create-home app && chown -R app:app /app
USER app
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
