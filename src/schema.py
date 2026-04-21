from pydantic import BaseModel, Field
from typing import List

class SearchPlan(BaseModel):
    reasoning: str = Field(description="Briefly explain the search logic.")
    queries: List[str] = Field(
        description="Bilingual search terms.",
        min_length=2 
    )

class RAGAnswer(BaseModel):
    answer: str = Field(description="Professional answer.")
    sources: List[str] = Field(description="Document sources.")
    confidence_score: float = Field(description="Score 0.0-1.0.")