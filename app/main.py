# app/main.py
from app.db import db
from fastapi import FastAPI  # You can remove Request if it's not used elsewhere
from dotenv import load_dotenv
import os
from fastapi.middleware.cors import CORSMiddleware
from .api import router
from .core import MovieRecommendationSystem

# Load environment variables from .env file
load_dotenv()

CSV_FILE_PATH = "data/IMDB TMDB Movie Metadata Big Dataset (1M).csv"

app = FastAPI(
    title="Movie Recommendation API",
    description="Get AI-powered movie recommendations based on your mood and preferences",
    version="1.0.0"
)

origins = [
    "http://localhost:5173",
    # You can add other origins here if needed, e.g., your deployed frontend URL
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # Allows specific origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)
# --- CORS MIDDLEWARE END ---



@app.on_event("startup")
async def startup_event():
    # ... this function stays the same ...
    print("🎬 Starting Movie Recommendation API...")

    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
    uri = os.getenv("MONGODB_URI")
    database_name = os.getenv("DATABASE_NAME")
    
    if not uri :
        print("❌ MONGODB_URI environment variable is not set.")
        exit(1)
    if not database_name:
        print("❌ DATABASE_NAME environment variable is not set.")
        exit(1)

    if not GEMINI_API_KEY:
        print("⚠️ Warning: GEMINI_API_KEY not found. AI enhancement will be disabled.")

    db.connect(uri, database_name)

    try:
        recommender = MovieRecommendationSystem(GEMINI_API_KEY, CSV_FILE_PATH)
        recommender.initialize_database()
        app.state.recommender = recommender
        print("✅ Movie recommendation system ready!")

    except Exception as e:
        print(f"❌ Failed to initialize recommender: {e}")
        raise e
    
    
@app.on_event("shutdown")
async def shutdown_event():
    db.disconnect()



# --- REMOVE THE get_recommender FUNCTION FROM HERE ---
# def get_recommender(request: Request) -> MovieRecommendationSystem:
#     return request.app.state.recommender

# Include the API router
app.include_router(router)

