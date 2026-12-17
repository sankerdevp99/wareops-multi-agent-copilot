FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
RUN pip install --no-cache-dir ".[app]"
EXPOSE 8501
# Pass the key at run time: docker run -e GEMINI_API_KEY=... -p 8501:8501 wareops
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
