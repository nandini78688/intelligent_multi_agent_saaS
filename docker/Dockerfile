FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# Change this to match whatever script boots your API layer (e.g., backend.api:app or backend.main:app)
CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]