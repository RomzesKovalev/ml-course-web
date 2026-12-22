FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 portal
COPY . .
RUN mkdir -p /app/media /app/staticfiles && chown portal:portal /app/media /app/staticfiles
USER portal
CMD ["sh", "docker/start.sh"]
