FROM python:3.12-slim
RUN pip install --no-cache-dir google-auth requests
COPY relay.py /app/relay.py
WORKDIR /app
ENV PORT=8080
CMD ["python", "relay.py"]
