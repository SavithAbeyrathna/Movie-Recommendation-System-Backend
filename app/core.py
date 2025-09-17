import google.generativeai as genai
import pandas as pd
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from dataclasses import dataclass
import ast

# ===============================================================
# 1. UPDATED Movie Dataclass
# ===============================================================
@dataclass
class Movie:
    movie_id: int
    imdb_id: str  # NEW: Added IMDb ID
    title: str
    year: int
    director: str
    actors: str
    rating: float
    runtime: int
    genres: List[str]
    revenue: int
    certificate: str
    overview: str
    tagline: str
    keywords: str
    poster_path: str
    poster_link: str

    def get_description(self) -> str:
        # This method remains the same
        genres_str = ', '.join(self.genres) if self.genres else 'N/A'
        actors_str = self.actors if self.actors else 'N/A'
        tagline_str = f"Tagline: {self.tagline}" if self.tagline else ""
        description = (
            f"{self.title} ({self.year}) is a {genres_str} film directed by {self.director}. "
            f"Starring {actors_str}. "
            f"{tagline_str} "
            f"It has an IMDb rating of {self.rating}/10 and a runtime of {self.runtime} minutes. "
            f"Overview: {self.overview} "
            f"Keywords: {self.keywords}"
        )
        return description.strip().replace("  ", " ")


# ===============================================================
# 2. UPDATED MovieDataLoader Class
# ===============================================================
class MovieDataLoader:
    def __init__(self, csv_file_path: str):
        self.csv_file_path = csv_file_path
        self.movies = []

    def load_movies(self) -> List[Movie]:
        try:
            print("Attempting to load CSV with the robust python engine...")
            df = pd.read_csv(
                self.csv_file_path,
                on_bad_lines='skip',
                engine='python'
            )
            print(f"Loaded {len(df)} rows from CSV")

            df = self._clean_data(df)
            print(f"After cleaning, {len(df)} movies are ready to be loaded.")

            movies = []
            for _, row in df.iterrows():
                try:
                    movie = Movie(
                        movie_id=int(row['id']),
                        imdb_id=str(row['imdb_id']).strip(), # ADDED: Load imdb_id
                        title=str(row['title']).strip(),
                        year=int(row['release_year']),
                        director=str(row['Director']).strip(),
                        actors=row['actors_str'],
                        rating=float(row['IMDB_Rating']),
                        runtime=int(row['runtime']),
                        genres=row['parsed_genres'],
                        revenue=int(row['revenue']),
                        certificate=str(row['Certificate']).strip(),
                        overview=str(row['overview']).strip(),
                        tagline=str(row['tagline']).strip(),
                        keywords=str(row['all_combined_keywords']).strip(),
                        poster_path=str(row['poster_path']).strip(),
                        poster_link=str(row['Poster_Link']).strip()
                    )
                    movies.append(movie)
                except (ValueError, TypeError) as e:
                    continue

            print(f"Successfully processed and created {len(movies)} movie objects.")
            self.movies = movies
            return movies
        except Exception as e:
            print(f"Error during the loading process: {e}")
            return []

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        print("Starting data cleaning process...")
        df = df.drop_duplicates(subset=['title', 'release_year'], keep='first')
        numeric_cols = ['IMDB_Rating', 'runtime', 'revenue', 'release_year', 'id']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # We also need 'imdb_id' to be present to create links
        df = df.dropna(subset=['title', 'overview', 'release_year', 'id', 'imdb_id'])
        print(f"Rows after dropping essential NaNs: {len(df)}")

        # ADDED: Fill missing imdb_id with an empty string
        df.fillna({
            'Director': 'Unknown', 'Certificate': 'Not Rated', 'IMDB_Rating': 0.0,
            'runtime': 0, 'revenue': 0, 'tagline': '', 'all_combined_keywords': '',
            'poster_path': '', 'Poster_Link': '', 'imdb_id': ''
        }, inplace=True)

        df['release_year'] = df['release_year'].astype(int)
        star_cols = ['Star1', 'Star2', 'Star3', 'Star4']
        for col in star_cols:
            df[col] = df[col].astype(str).fillna('')
        df['actors_str'] = df[star_cols].apply(lambda x: ', '.join(filter(None, x)).strip(', '), axis=1)
        
        def parse_string_list(s: str) -> List[str]:
            try:
                if pd.isna(s): return []
                parsed_list = ast.literal_eval(s)
                return [str(item) for item in parsed_list] if isinstance(parsed_list, list) else []
            except (ValueError, SyntaxError, TypeError):
                return []
        df['parsed_genres'] = df['genres_list'].apply(parse_string_list)
        print("Data cleaning finished.")
        return df

# ===============================================================
# 3. EmotionalPromptEnhancer Class (No Changes)
# ===============================================================
class EmotionalPromptEnhancer:
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model)
        self.generation_config = genai.types.GenerationConfig(
            temperature=0.7, max_output_tokens=200, top_p=0.8, top_k=40
        )

    def enhance_prompt(self, user_prompt: str) -> str:
        enhancement_prompt = f"""
        You are an expert film curator who understands the deep emotional and psychological aspects of cinema.
        A user is looking for a movie and said: "{user_prompt}"
        Please enhance this request by:
        1. Identifying the underlying emotions, moods, and psychological needs
        2. Adding context about cinematography, atmosphere, and storytelling style they might prefer
        3. Including relevant themes, character archetypes, or narrative structures
        4. Considering the type of emotional journey or experience they're seeking
        5. Adding descriptive words about pacing, tone, and visual style
        6. Make sure to include set of suitable genre and taglines in the enhance prompt
        Create an enhanced, emotionally-rich description that captures both explicit preferences and implicit emotional desires. Focus on the cinematic experience and emotional impact.
        Keep it detailed but concise (under 150 words).
        Enhanced movie search description:
        """
        try:
            response = self.model.generate_content(
                enhancement_prompt, generation_config=self.generation_config
            )
            enhanced = response.text.strip()
            print(f"Enhanced prompt: {enhanced}")
            return enhanced
        except Exception as e:
            print(f"Error enhancing prompt with Gemini: {e}")
            return user_prompt


# ===============================================================
# 4. UPDATED MovieVectorDatabase Class
# ===============================================================
class MovieVectorDatabase:
    def __init__(self, collection_name: str = "new_movies_db", persist_directory: str = "./movie_chroma_db_new"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        try:
            self.collection = self.client.get_collection(collection_name)
            print(f"Loaded existing collection '{collection_name}' with {self.collection.count()} movies")
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "New movie database with rich metadata"}
            )
            print(f"Created new movie collection: '{collection_name}'")

    def add_movies(self, movies: List[Movie], batch_size: int = 100):
        print(f"Adding {len(movies)} movies to vector database...")
        for i in range(0, len(movies), batch_size):
            batch = movies[i:i + batch_size]
            documents, metadatas, ids = [], [], []
            for movie in batch:
                documents.append(movie.get_description())
                # ADDED: imdb_id to the metadata dictionary
                metadatas.append({
                    "imdb_id": movie.imdb_id,
                    "title": movie.title, "year": movie.year, "director": movie.director,
                    "actors": movie.actors, "rating": movie.rating, "runtime": movie.runtime,
                    "genres": ", ".join(movie.genres), "revenue": movie.revenue,
                    "certificate": movie.certificate, "overview": movie.overview,
                    "poster_path": movie.poster_path, "poster_link": movie.poster_link
                })
                ids.append(f"movie_{movie.movie_id}")
            print(f"Processing batch {i // batch_size + 1}/{(len(movies) - 1) // batch_size + 1}...")
            embeddings = self.encoder.encode(documents, show_progress_bar=True).tolist()
            self.collection.add(documents=documents, embeddings=embeddings, metadatas=metadatas, ids=ids)
        print(f"Successfully added {len(movies)} movies to the database")

    def search_movies(self, enhanced_prompt: str, top_k: int = 10, min_rating: float = 0.0) -> List[Dict[str, Any]]:
        print(f"Searching for movies with prompt: {enhanced_prompt[:100]}...")
        query_embedding = self.encoder.encode([enhanced_prompt]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=100,
            where={"rating": {"$gte": min_rating}},
            include=["documents", "metadatas", "distances"]
        )

        recommendations, seen_titles = [], set()
        for i in range(len(results['documents'][0])):
            metadata = results['metadatas'][0][i]
            if metadata.get('title') in seen_titles: continue

            # ADDED: imdb_id to the final results dictionary
            recommendations.append({
                'imdb_id': metadata.get('imdb_id'),
                'title': metadata.get('title'),
                'year': metadata.get('year'),
                'director': metadata.get('director'),
                'actors': metadata.get('actors'),
                'rating': metadata.get('rating'),
                'runtime': metadata.get('runtime'),
                'genres': metadata.get('genres'),
                'certificate': metadata.get('certificate'),
                'overview': metadata.get('overview'),
                'poster_path': metadata.get('poster_path'),
                'poster_link': metadata.get('poster_link'),
                'similarity_score': 1 - results['distances'][0][i]
            })
            seen_titles.add(metadata.get('title'))

        return recommendations[:top_k]

    def get_stats(self) -> Dict[str, Any]:
        # (This method remains unchanged)
        count = self.collection.count()
        if count == 0: return {'total_movies': 0}
        sample = self.collection.get(limit=min(1000, count), include=["metadatas"])
        if sample['metadatas']:
            all_genres = [g.strip() for m in sample['metadatas'] for g in m.get('genres', '').split(',') if g.strip()]
            ratings = [m.get('rating', 0) for m in sample['metadatas']]
            years = [m.get('year', 0) for m in sample['metadatas']]
            return {
                'total_movies': count,
                'genre_distribution': pd.Series(all_genres).value_counts().to_dict(),
                'avg_rating': np.mean(ratings) if ratings else 0,
                'rating_range': [min(ratings), max(ratings)] if ratings else [0, 0],
                'year_range': [min(years), max(years)] if years else [0, 0],
                'top_genres': pd.Series(all_genres).value_counts().head(10).to_dict()
            }
        return {'total_movies': count}


# ===============================================================
# 5. MovieRecommendationSystem Class (No Changes)
# Note: There were duplicate __init__ methods, I've cleaned that up.
# ===============================================================
class MovieRecommendationSystem:
    def __init__(self, gemini_api_key: str, csv_file_path: str):
        self.prompt_enhancer = EmotionalPromptEnhancer(gemini_api_key)
        self.vector_db = MovieVectorDatabase()
        self.data_loader = MovieDataLoader(csv_file_path)
        self.movies_loaded = False

    def initialize_database(self, force_reload: bool = False):
        current_count = self.vector_db.collection.count()
        if current_count > 0 and not force_reload:
            print(f"Database already contains {current_count} movies. Use force_reload=True to rebuild.")
            self.movies_loaded = True
            return
        if force_reload:
            print("Force reload enabled. Deleting existing collection...")
            try:
                self.vector_db.client.delete_collection(name=self.vector_db.collection.name)
                self.vector_db.collection = self.vector_db.client.create_collection(name=self.vector_db.collection.name)
            except Exception as e:
                print(f"Could not delete collection, may not exist. Error: {e}")
        print("Loading movies from CSV...")
        movies = self.data_loader.load_movies()
        if movies:
            self.vector_db.add_movies(movies)
            self.movies_loaded = True
            print("Database initialization complete!")
        else:
            print("Failed to load movies from CSV")

    def recommend_movies(self, user_prompt: str, top_k: int = 5, min_rating: float = 6.0,
                         enhance_prompt: bool = True) -> Dict[str, Any]:
        if not self.movies_loaded:
            raise ValueError("Database not initialized. Call initialize_database() first.")
        print(f"\nOriginal request: {user_prompt}")
        enhanced_prompt = self.prompt_enhancer.enhance_prompt(user_prompt) if enhance_prompt else user_prompt
        recommendations = self.vector_db.search_movies(enhanced_prompt, top_k=top_k, min_rating=min_rating)
        return {'original_prompt': user_prompt, 'enhanced_prompt': enhanced_prompt, 'recommendations': recommendations}

    def get_database_stats(self) -> Dict[str, Any]:
        return self.vector_db.get_stats()

    def search_by_filters(self, genre: str = None, min_year: int = None,
                          max_year: int = None, min_rating: float = None) -> List[Dict[str, Any]]:
        filter_prompt = "movies"
        if genre: filter_prompt += f" in the {genre} genre"
        if min_year: filter_prompt += f" from {min_year} onwards"
        if max_year: filter_prompt += f" before {max_year}"
        return self.vector_db.search_movies(filter_prompt, top_k=20, min_rating=min_rating or 0.0)


# ===============================================================
# 6. Main Execution Block (No Changes Needed)
# ===============================================================
def main():
    GEMINI_API_KEY = "your-gemini-api-key-here"
    CSV_FILE_PATH = "IMDB TMDB Movie Metadata Big Dataset (1M).csv"

    print("Initializing Movie Recommendation System...")
    recommender = MovieRecommendationSystem(GEMINI_API_KEY, CSV_FILE_PATH)
    recommender.initialize_database(force_reload=False)

    print("\n" + "=" * 60)
    print("DATABASE STATISTICS")
    stats = recommender.get_database_stats()
    print(f"Total movies in DB: {stats.get('total_movies', 0)}")
    if stats.get('total_movies', 0) > 0:
        print(f"Average rating: {stats.get('avg_rating', 0):.2f}")
        print("\nTop 5 genres:")
        for genre, count in list(stats.get('top_genres', {}).items())[:5]:
            print(f"  - {genre}: {count} movies")
    print("=" * 60)

    test_prompts = ["A dark and gritty crime thriller with a complex mystery"]

    print("\n" + "=" * 60)
    print("MOVIE RECOMMENDATIONS")
    print("=" * 60)
    for prompt in test_prompts:
        print(f"\n{'-' * 80}\nREQUEST: {prompt}\n{'-' * 80}")
        try:
            results = recommender.recommend_movies(prompt, top_k=3, min_rating=7.0)
            print(f"\nTop 3 Recommendations:")
            for i, movie in enumerate(results['recommendations'], 1):
                # ADDED: Print imdb_id to show it's working
                imdb_link = f"https://www.imdb.com/title/{movie.get('imdb_id')}/" if movie.get('imdb_id') else "N/A"
                print(f"\n{i}. {movie['title']} ({movie['year']})")
                print(f"   Director: {movie['director']}")
                print(f"   Genres: {movie['genres']}")
                print(f"   Rating: {movie['rating']}/10 | Certificate: {movie['certificate']}")
                print(f"   IMDb Link: {imdb_link}")
                print(f"   Similarity: {movie['similarity_score']:.3f}")
                print(f"   Poster Link: {movie['poster_link']}")
                print(f"   Overview: {movie['overview'][:150]}...")
        except Exception as e:
            print(f"Error getting recommendations: {e}")

if __name__ == "__main__":
    main()