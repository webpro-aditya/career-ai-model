# CareerAI Model Server

FastAPI service that exposes `/v1/score_resume` and calls a vLLM OpenAI-compatible server.

## Run (on GPU server)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export VLLM_URL=http://127.0.0.1:8000
export MODEL_NAME=career-ai-model

uvicorn server:app --host 0.0.0.0 --port 9000
```