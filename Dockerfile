# The online exam server (built from the deploy/ folder that make_deploy.py creates)
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt
COPY . .
# results, screenshots and the login key go to the kept disk mounted at /data
ENV EXAM_RECORDS_DIR=/data/records EXAM_HTTPS=1 PYTHONUNBUFFERED=1
# one process (the face model and the face check votes live in memory), many threads
CMD gunicorn wsgi:app --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 8 --timeout 120
