PY ?= python
export PYTHONPATH := src:.

.PHONY: install dev ingest ingest-offline run tunnel client test lint eval eval-full scenarios loadtest report docker-up docker-down monitoring

install:            ## install runtime deps
	$(PY) -m pip install -e .

dev:                ## install everything for development
	$(PY) -m pip install -e ".[dev,client,report]"

ingest:             ## embed the knowledge base (OpenAI) -> data/index/kb_index.json
	$(PY) scripts/ingest_kb.py

ingest-offline:     ## embed the knowledge base without API calls (lower quality)
	$(PY) scripts/ingest_kb.py --offline

run:                ## start the server on :8000
	uvicorn vaanidesk.main:app --host 0.0.0.0 --port 8000 --reload

tunnel:             ## expose :8000 publicly for Twilio (needs ngrok)
	ngrok http 8000

client:             ## talk to the agent from your laptop mic (use headphones)
	$(PY) scripts/local_mic_client.py

test:               ## unit + integration tests (offline, no API keys)
	$(PY) -m pytest -q

lint:
	ruff check .

eval:               ## run the hand-written core scenarios
	$(PY) -m evals.runner --scenarios evals/scenarios/core.yaml

eval-full:          ## run all 160+ scenarios with LLM judge
	$(PY) -m evals.runner --scenarios evals/scenarios --concurrency 8 --judge

scenarios:          ## regenerate the 150 templated scenarios
	$(PY) -m evals.generate_scenarios --n 150

loadtest:           ## 10 concurrent calls (needs loadtest/audio/utterance.wav and a running server)
	$(PY) loadtest/concurrent_calls.py --wav loadtest/audio/utterance.wav --calls 10 --turns 3

report:             ## latency table + chart from recorded calls
	$(PY) scripts/latency_report.py --chart docs/latency_breakdown.png

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

monitoring:         ## also start Prometheus (:9090) and Grafana (:3000)
	docker compose --profile monitoring up -d
