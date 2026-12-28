FROM python:3.11-slim
RUN useradd -m -u 1000 demo
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
USER demo
ENV HOME=/home/demo OPENBLAS_NUM_THREADS=1
EXPOSE 7860
CMD ["python", "-u", "app.py"]
