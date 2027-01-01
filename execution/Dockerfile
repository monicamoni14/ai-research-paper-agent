FROM python:3.11-slim

WORKDIR /workspace

# Install NumPy
RUN pip install --no-cache-dir numpy

# Install CPU-only PyTorch
RUN pip install --no-cache-dir \
    torch \
    --index-url https://download.pytorch.org/whl/cpu

# Create non-root execution user
RUN useradd --uid 10001 --create-home executor

USER 10001:10001

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

CMD ["python", "--version"]