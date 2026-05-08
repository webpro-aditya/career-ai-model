import json
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ValidationError
import httpx

from models import ResumeScore

VLLM_URL = os.getenv("VLLM_URL", "http://127.0.0.1:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "career-ai-model")

app = FastAPI(title="CareerAI Model Server")

class ResumeInput(BaseModel):
    resume_text: str
    job_title: str | None = None
    target_role: str | None = None


async def call_vllm(messages, temperature: float = 0.2, max_tokens: int = 1024) -> str:
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(
                f"{VLLM_URL}/v1/chat/completions",
                json={
                    "model": MODEL_NAME,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=90,
            )
        except httpx.HTTPError as e:
            raise HTTPException(status_code=500, detail=f"vLLM request failed: {str(e)}")

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise HTTPException(status_code=500, detail="Invalid response shape from vLLM")


@app.post("/v1/score_resume", response_model=ResumeScore)
async def score_resume(payload: ResumeInput):
    system_prompt = (
        "You are an expert resume reviewer. "
        "Read the resume and return ONLY a valid JSON object matching this schema:\n"
        "{\n"
        "  \"clarity\": number from 0 to 10,\n"
        "  \"relevance\": number from 0 to 10,\n"
        "  \"impact\": number from 0 to 10,\n"
        "  \"formatting\": number from 0 to 10,\n"
        "  \"keyword_score\": number from 0 to 10,\n"
        "  \"overall_score\": number from 0 to 10,\n"
        "  \"strengths\": [list of short strings],\n"
        "  \"weaknesses\": [list of short strings],\n"
        "  \"recommendations\": [list of short strings]\n"
        "}\n"
        "Return ONLY this JSON. Do not include any extra text."
    )

    user_prompt = f"Resume:\n{payload.resume_text}\n"
    if payload.job_title:
        user_prompt += f"\nTarget job title: {payload.job_title}"
    if payload.target_role:
        user_prompt += f"\nTarget role/industry: {payload.target_role}"

    raw_text = await call_vllm(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=512,
    )

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Model returned invalid JSON")

    try:
        validated = ResumeScore(**parsed)
    except ValidationError as e:
        raise HTTPException(status_code=500, detail={"validation_errors": e.errors()})

    return validated