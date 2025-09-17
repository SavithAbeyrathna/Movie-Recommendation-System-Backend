from fastapi import Request
from .core import MovieRecommendationSystem

def get_recommender(request: Request) -> MovieRecommendationSystem:
    """
    Dependency function to get the shared instance of the recommender system.
    """
    return request.app.state.recommender