from pymongo import MongoClient
from pymongo.server_api import ServerApi
from typing import List, Dict, Any, Optional

class Database:
    """
    A class to manage connections and operations for a MongoDB database,
    including paginated queries for movies.
    """
    def __init__(self):
        self.client: Optional[MongoClient] = None
        self.db = None
        self.collection = None

    def connect(self, mongo_uri: str, database_name: str):
        """
        Establishes a connection to the MongoDB server.
        """
        try:
            self.client = MongoClient(mongo_uri, server_api=ServerApi('1'))
            self.db = self.client[database_name]
            self.collection = self.db["movies"]
            self.client.admin.command('ping')
            print("✅ MongoDB connected")
        except Exception as e:
            print(f"❌ Could not connect to MongoDB: {e}")
            self.client = None
            self.db = None
            self.collection = None

    def disconnect(self):
        """
        Closes the connection to the MongoDB server.
        """
        if self.client:
            self.client.close()
            print("🔌 Disconnected from MongoDB.")
            
    def _format_results(self, movie_list: List[Dict]) -> List[Dict[str, Any]]:
        # ... (_format_results method is unchanged) ...
        output_movies = []
        for movie in movie_list:
            if movie.get('poster_path'):
                poster_link = 'https://image.tmdb.org/t/p/w500' + str(movie['poster_path'])
            else:
                poster_link = movie.get('Poster_Link')
                
            actors_list = [movie.get("Star1"), movie.get("Star2"), movie.get("Star3"), movie.get("Star4")]
            actors = ", ".join([actor for actor in actors_list if actor])
    

                          
            output_movies.append({
                'title': movie.get('title'),
                'year': int(movie['release_year']) if movie.get('release_year') is not None else None,
                'director': movie.get('Director'),
                'actors': actors,
                'rating': movie.get('IMDB_Rating'),
                'runtime': movie.get('runtime'),
                'genres': movie.get('genres_list'),
                'poster_link': poster_link,
                'imdb_link': 'https://www.imdb.com/title/' + str(movie.get('imdb_id')) if movie.get('imdb_id') else None
            })            
        return output_movies        

    def get_by_genre(self, genre: str, page: int = 1, size: int = 20) -> List[Dict[str, Any]]:
        """
        Gets a paginated list of movies for a given genre from MongoDB
        using a case-insensitive regex search on the 'genres_list' string.
        """
        if not self.collection:
            return []

        skip_amount = (page - 1) * size
        
        # Use a case-insensitive regex to find the genre within the string
        # e.g., finds "Action" inside "['Science Fiction', 'Action', 'Adventure']"
        query = {"genres_list": {"$regex": genre, "$options": "i"}}
        
        projection = {
            "title": 1, "release_year": 1, "Director": 1,
            "Star1":1, "Star2":1,  "Star3":1,  "Star4":1,
            "IMDB_Rating": 1, "runtime": 1, "genres_list": 1,
            "Poster_Link": 1, "poster_path": 1, "imdb_id": 1, "_id": 0
        }
        
        movies_cursor = self.collection.find(query, projection).skip(skip_amount).limit(size)
        
        return self._format_results(list(movies_cursor)) 

    def get_by_actor(self, actor: str, page: int = 1, size: int = 20) -> List[Dict[str, Any]]:
        """
        Gets a paginated list of movies for a given actor from MongoDB.

        Args:
            actor (str): The actor's name to search for.
            page (int): The page number to retrieve.
            size (int): The number of movies per page.

        Returns:
            List[Dict[str, Any]]: A list of movie documents.
        """
        if not self.collection:
            return []
            
        normalized_actor = actor.strip().lower()
        skip_amount = (page - 1) * size

        # Case-insensitive regex search on the four Star fields
        query = {"$or": [
            {"Star1": {"$regex": f"^{normalized_actor}$", "$options": "i"}},
            {"Star2": {"$regex": f"^{normalized_actor}$", "$options": "i"}},
            {"Star3": {"$regex": f"^{normalized_actor}$", "$options": "i"}},
            {"Star4": {"$regex": f"^{normalized_actor}$", "$options": "i"}}
        ]}
        
        projection = {
            "title": 1, "release_year": 1, "Director": 1, 
            "Star1":1, "Star2":1,  "Star3":1,  "Star4":1,
            "IMDB_Rating": 1, "runtime": 1, "genres_list": 1,
            "Poster_Link": 1, "poster_path": 1, "imdb_id": 1, "_id": 0
        }
        movies_cursor = self.collection.find(query, projection).skip(skip_amount).limit(size)
        
        return self._format_results(list(movies_cursor)) 

# Create a single, shared instance of the database
db = Database()