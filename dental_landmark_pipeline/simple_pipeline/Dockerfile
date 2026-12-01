# CPU image for the PointNet++ baseline API. Build from simple_pipeline/:
#   docker build -t dental-simple .
#   docker run -p 8080:8080 -v C:\path\to\ckpts:/ckpt:ro dental-simple
# Weights are NOT in the image: they are mounted at /ckpt (seg.pt, lm.pt).
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 CKPT_DIR=/ckpt
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY datasets/ datasets/
COPY models/ models/
COPY utils/ utils/
COPY infer.py serve.py ./

RUN useradd --create-home app
USER app
EXPOSE 8080
# Cloud Run sets $PORT; no access log so request details are not recorded
CMD ["sh", "-c", "exec uvicorn serve:app --host 0.0.0.0 --port ${PORT} --no-access-log"]
