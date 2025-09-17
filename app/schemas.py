# app/schemas.py
from pydantic import BaseModel
from typing import List, Optional

class MovieRequest(BaseModel):
    prompt: str
    top_k: Optional[int] = 5
    min_rating: Optional[float] = 6.0
    enhance_prompt: Optional[bool] = True

class MovieResponse(BaseModel):    
    actors : str
    runtime : float
    genres : str
    poster_link : str 
    title: str
    year: int
    director: str
    rating: float
    description: str
    imdb_link : str

class RecommendationResponse(BaseModel):
    original_prompt: str
    enhanced_prompt: Optional[str]
    recommendations: List[MovieResponse]
    total_found: int
    
