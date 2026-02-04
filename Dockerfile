# -------------------------------------------------
# Base
# -------------------------------------------------
FROM python:3.11-slim

WORKDIR /app

# -------------------------------------------------
# System deps
# -------------------------------------------------
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# -------------------------------------------------
# Python deps first (cache layer)
# -------------------------------------------------
COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# -------------------------------------------------
# Copy ONLY needed source (faster)
# -------------------------------------------------
COPY . .


# -------------------------------------------------
# FastAPI port
# -------------------------------------------------
EXPOSE 8000

# -------------------------------------------------
# Start FastAPI
# -------------------------------------------------
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
