import json
import chromadb
from google import genai
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# Define a strict boolean schema for our Gatekeeper Agent
class VerificationSchema(BaseModel):
    is_true_match: bool = Field(description="True if the candidate strictly satisfies all logical constraints, rules, and negations in the query. False otherwise.")
    reasoning: str = Field(description="A brief explanation of why the candidate passes or fails the specific query rules.")

class ApexAgentRouter:
    def __init__(self):
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_collection(name="candidate_profiles")
        self.ai_client = genai.Client(http_options={'api_version': 'v1'})

    def verified_search(self, recruiter_query: str):
        print(f"1. Fetching initial vector space matches for: '{recruiter_query}'...")
        
        # Get raw vector matches
        response = self.ai_client.models.embed_content(
            model="gemini-embedding-2",
            contents=recruiter_query
        )
        query_vector = response.embeddings[0].values
        raw_results = self.collection.query(query_embeddings=[query_vector], n_results=5)
        
        verified_candidates = []
        
        print("\n2. Activating Conditional Agent Validation Layer...")
        # Loop through each vector match and verify them with an LLM decision block
        for i in range(len(raw_results['documents'][0])):
            candidate_name = raw_results['metadatas'][0][i]['name']
            candidate_text = raw_results['documents'][0][i]
            vector_dist = raw_results['distances'][0][i]
            
            agent_prompt = f"""
            You are a strict Talent Verification Agent. Your job is to verify if a candidate matches the recruiter's logical rules. 
            Pay absolute attention to negations like 'NOT', 'WITHOUT', 'NO', or 'NEVER'.
            
            RECRUITER QUERY CONSTRAINTS:
            "{recruiter_query}"
            
            CANDIDATE TEXT DATA:
            {candidate_text}
            """
            
            # Use a deterministic generation call to check the data
            verification_response = self.ai_client.models.generate_content(
                model='gemini-2.5-flash',
                contents=agent_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VerificationSchema,
                    temperature=0.0, # Complete deterministic validation
                ),
            )
            
            verification_result = VerificationSchema(**json.loads(verification_response.text))
            
            # Conditional Routing Block
            if verification_result.is_true_match:
                verified_candidates.append({
                    "name": candidate_name,
                    "text": candidate_text,
                    "distance": vector_dist,
                    "reason": verification_result.reasoning
                })
            else:
                print(f"❌ Filtering Out {candidate_name} -> Reason: {verification_result.reasoning}")
                
        return verified_candidates

if __name__ == "__main__":
    router = ApexAgentRouter()
    query = "Someone who has not done any internship"
    final_pool = router.verified_search(query)
    
    print("\n--- FINAL VERIFIED CANDIDATES PANEL ---")
    for candidate in final_pool:
        print(f"✅ {candidate['name']} passed the verification step!")