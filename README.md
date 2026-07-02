# Model Serving API

> A trained ML model wrapped in a production **FastAPI** service — containerized and ready to deploy to any cloud.

![status](https://img.shields.io/badge/status-active-success) ![python](https://img.shields.io/badge/python-3.11-blue) ![license](https://img.shields.io/badge/license-MIT-green)

This closes the "cloud + production/MLOps" gap. It proves I can take a model out of a notebook and expose it as a reliable, monitored, documented service that real applications consume.

## Why it matters (business translation)
A model only creates value once something can call it. This is the deployment layer every AI initiative needs: an HTTP endpoint, input validation, health checks, latency/cost visibility, and container portability.

## Reference architecture
```mermaid
flowchart LR
  client[Client / app] -->|POST /predict| api[FastAPI service]
  api --> validate[Pydantic validation]
  validate --> model[(Loaded model.pkl)]
  model --> resp[Prediction + latency header]
  api --> health[/GET /health/]
```

## Quickstart (local)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                 # creates model.pkl (demo rebound model)
uvicorn app.main:app --reload   # http://127.0.0.1:8000/docs
```

Test it:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"minutes": 32, "team_pace": 100, "opp_fg_pct": 0.46, "last10_reb": 8.5, "height_adv": 2.0}'
```

## Docker
```bash
docker build -t model-serving-api .
docker run -p 8000:8000 model-serving-api
```

## Deploy (pick one)
- **Render / Railway / Fly.io**: point at this repo; it builds the Dockerfile automatically (fastest path to a public URL).
- **AWS**: push image to ECR, run on App Runner or ECS Fargate.
- **GCP**: `gcloud run deploy` from the container (Cloud Run).

## Endpoints
- `GET /health` — liveness check
- `POST /predict` — returns a prediction; response includes an `X-Process-Time-ms` header
- `GET /docs` — auto-generated OpenAPI docs

## Results
- Exposes a typed `/predict` endpoint with input validation, a `/health` check, and per-request latency reported via the `X-Process-Time-ms` header.
- Containerized with Docker for a one-command deploy to any cloud (Render / AWS / GCP).

## License
MIT
