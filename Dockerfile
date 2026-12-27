FROM node:24-slim AS dashboard
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-app.txt ./
RUN python -m pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir -r requirements.txt -r requirements-app.txt
COPY causal_graph/ causal_graph/
COPY --from=dashboard /ui/dist frontend/dist
RUN mkdir -p /app/state
ENV CG_DATABASE=sqlite:////app/state/investigations.db
EXPOSE 8000
CMD ["python","-m","uvicorn","causal_graph.api:app","--host","0.0.0.0","--port","8000"]
