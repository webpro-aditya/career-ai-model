from pydantic import BaseModel, Field
from typing import List

class ResumeScore(BaseModel):
    clarity: float = Field(ge=0, le=10)
    relevance: float = Field(ge=0, le=10)
    impact: float = Field(ge=0, le=10)
    formatting: float = Field(ge=0, le=10)
    keyword_score: float = Field(ge=0, le=10)
    overall_score: float = Field(ge=0, le=10)

    strengths: List[str]
    weaknesses: List[str]
    recommendations: List[str]