FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md config.yaml ./
COPY src src
COPY dashboard dashboard

RUN pip install --no-cache-dir .

EXPOSE 8501

ENV PYTHONUNBUFFERED=1
ENV STREAMLIT_SERVER_HEADLESS=true

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
