# Use a lightweight python base image
FROM python:3.10-slim

# Set environment configurations
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies (e.g. for image processing and standard diagnostics)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements to leverage Docker caching
COPY requirements.txt .

# Install dependencies, prioritizing CPU-only torch wheel to keep container size small
RUN pip install --upgrade pip && \
    pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy the application source code and configurations
COPY api/ ./api/
COPY models/ ./models/
COPY data/ ./data/
COPY utils/ ./utils/
COPY training/ ./training/
COPY config.yaml .
COPY checkpoints/ ./checkpoints/

# Expose the API server port
EXPOSE 8000

# Execute uvicorn server mapping standard hosts
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
