FROM python:3.12-slim
WORKDIR /opt/food101
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TORCH_NUM_THREADS=2

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.8.0 torchvision==0.23.0
COPY app/requirements.txt /tmp/food101-requirements.txt
RUN pip install --no-cache-dir -r /tmp/food101-requirements.txt

COPY app/main.py ./app/main.py
COPY artifacts/model.pt artifacts/metrics.json ./artifacts/
USER 10001
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
