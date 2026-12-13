FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    TORCH_NUM_THREADS=2 \
    MALLOC_ARENA_MAX=2

WORKDIR /app

COPY requirements.txt ./

RUN pip install --upgrade pip \
    && sed -e '/^torch>=/d' -e '/^torchvision>=/d' -e '/^torchaudio>=/d' requirements.txt > /tmp/requirements-docker.txt \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio \
    && pip install -r /tmp/requirements-docker.txt

COPY setup.py README.md ./
COPY sentryfl ./sentryfl

RUN pip install --no-deps .

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://localhost:5000/health', timeout=3)"

CMD ["uvicorn", "sentryfl.api.app:app", "--host", "0.0.0.0", "--port", "5000"]