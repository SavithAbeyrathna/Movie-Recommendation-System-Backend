# app/api.py
import json
from fastapi import APIRouter, HTTPException, Depends
from app.db import db
from .schemas import MovieRequest, RecommendationResponse, MovieResponse
from .dependencies import get_recommender # <<< CHANGE THIS LINE
from .core import MovieRecommendationSystem


router = APIRouter()

@router.get("/", tags=["General"])
async def root():
    """Health check endpoint"""
    return {
        "message": "Movie Recommendation API is running!",
        "docs": "/docs",
        "health": "/health"
    }


@router.get("/health", tags=["General"])
async def health_check(recommender: MovieRecommendationSystem = Depends(get_recommender)):
    """Health check with system status"""
    try:
        stats = recommender.get_database_stats()
        return {
            "status": "healthy",
            "total_movies": stats.get('total_movies', 0),
            "api_ready": True
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@router.post("/recommend", response_model=RecommendationResponse, tags=["Recommendations"])
async def get_recommendations(request: MovieRequest, recommender: MovieRecommendationSystem = Depends(get_recommender)):
    """Get movie recommendations based on user prompt"""
    try:
        results = recommender.recommend_movies(
            user_prompt=request.prompt,
            top_k=request.top_k,
            min_rating=request.min_rating,
            enhance_prompt=request.enhance_prompt
        )
        
        print(json.dumps(results['recommendations'], indent=2))
         
        movie_responses = [MovieResponse(
            title=movie['title'],
            year=movie['year'],
            director=movie['director'],
            actors=movie['actors'],
            rating=movie['rating'],
            runtime=movie['runtime'],
            genres=movie['genres'],
            description=movie['overview'],
            poster_link= 'https://image.tmdb.org/t/p/w500' + movie.get('poster_path') if movie.get('poster_path') else movie['poster_link']  , 
            imdb_link = 'https://www.imdb.com/title/' + movie.get('imdb_id') if movie.get('imdb_id') else '', 
        ) for movie in results['recommendations']]

        return RecommendationResponse(
            original_prompt=results['original_prompt'],
            enhanced_prompt=results.get('enhanced_prompt'),
            recommendations=movie_responses,
            total_found=len(movie_responses)
        )
       
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting recommendations: {str(e)}")


@router.get("/stats", tags=["General"])
async def get_database_stats(recommender: MovieRecommendationSystem = Depends(get_recommender)):
    """Get database statistics"""
    try:
        stats = recommender.get_database_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting stats: {str(e)}")


@router.post("/recommend/simple", tags=["Recommendations"])
async def simple_recommend(prompt: str, top_k: int = 3,
    recommender: MovieRecommendationSystem = Depends(get_recommender)):
    """Simple endpoint - just send prompt as query parameter"""
    try:
        results = recommender.recommend_movies(
            user_prompt=prompt,
            top_k=top_k,
            min_rating=6.0,
            enhance_prompt=True
        )

        simple_results = [{
            "title": movie['title'],
            "year": movie['year'],
            "rating": movie['rating'],
            "genre": movie['main_genre'],
            "match": f"{movie['similarity_score']:.1%}"
        } for movie in results['recommendations']]

        return {
            "prompt": results['enhanced_prompt'] or prompt,
            "movies": simple_results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    
@router.get("/genre/{genre_name}", tags=["Movies"])
async def get_movies_by_genre(genre_name: str):
    """
    Get a list of movies belonging to a specific genre, limited to the first 100 results.
    """
  
    # The complex filtering logic is now handled by the class method.
    results =  db.get_by_genre(genre_name, page=1, size=100)   
    if not results:
        # You can return an empty list or raise a 404 error
        # raise HTTPException(status_code=404, detail="No movies found for this genre")
        return []
        
    return results


# You can now add the new endpoint for actors just as easily
@router.get("/actor/{actor_name}", tags=["Movies"])
async def get_movies_by_actor(actor_name: str):
    """
    Get a list of movies starring a specific actor, limited to the first 100 results.
    """
    
    results = db.get_by_actor(actor_name, page=1, size=100)
    
    if not results:
        return []
        
    return results
