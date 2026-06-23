import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

class ApexSearchEngine:
    def __init__(self):
        print("Initializing APEX Semantic Query Engine...")
        
        # 1. Connect to the existing local database folder
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_collection(name="candidate_profiles")
        
        # 2. Lock client onto the stable v1 route just like vector_store.py
        self.ai_client = genai.Client(http_options={'api_version': 'v1'})
        print("✅ Query core initialized and synced.")

    def semantic_search(self, user_query: str, num_results: int = 1):
        print(f"\n🔍 Processing semantic query: '{user_query}'")
        
        # 3. Convert the natural language query into a vector matching array
        response = self.ai_client.models.embed_content(
            model="gemini-embedding-2",
            contents=user_query
        )
        query_vector = response.embeddings[0].values
        
        # 4. Search ChromaDB for mathematically closest matches
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=num_results
        )
        
        # 5. Parse and present the hits cleanly
        print("\n--- TOP MATCHING PROFILES FOUND ---")
        for i in range(len(results['documents'][0])):
            candidate_name = results['metadatas'][0][i]['name']
            document_payload = results['documents'][0][i]
            # Lower distance means closer mathematical alignment
            match_distance = results['distances'][0][i] 
            
            print(f"\n👤 Candidate: {candidate_name} (Vector Distance Score: {match_distance:.4f})")
            print("📄 Extracted Relevant Context Profile:")
            print(document_payload[:500] + "...") # Print first 500 characters
            print("-" * 40)

if __name__ == "__main__":
    try:
        engine = ApexSearchEngine()
        
        # Let's run a test query to see if it can find your skills!
        test_query = "Looking for a candidate with strong Python and data analytics foundation"
        engine.semantic_search(test_query)
        
    except Exception as e:
        print(f"An error occurred during query execution: {e}")