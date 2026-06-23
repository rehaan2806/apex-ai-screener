import json
import os
from typing import List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

# 1. Define the structural evaluation output schema using Pydantic
class EvaluationSchema(BaseModel):
    match_score: int = Field(description="Overall alignment score from 0 to 100 based on core requirements")
    matched_skills: List[str] = Field(description="Skills present in the resume that match the job description")
    missing_skills: List[str] = Field(description="Critical technical skills or tools missing from the candidate's profile")
    project_suggestions: List[str] = Field(description="2-3 specific project ideas or enhancements to bridge the skill gap")
    resume_feedback: str = Field(description="Actionable advice on how to improve the impact statements or structuring")

# 2. Evaluation Engine Function
def evaluate_candidate(resume_json_path: str, job_description_text: str):
    client = genai.Client()
    
    # Read our structured resume from Step 2
    with open(resume_json_path, 'r') as f:
        resume_data = f.read()
        
    print("Analyzing candidate profile against job specifications...")
    
    prompt = f"""
    You are an expert technical recruiting manager. Perform a rigorous gap analysis by comparing the candidate's structured resume profile against the target Job Description.
    
    TARGET JOB DESCRIPTION:
    {job_description_text}
    
    CANDIDATE STRUCTURED RESUME:
    {resume_data}
    """
    
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EvaluationSchema,
            temperature=0.2, # Slightly low to prevent random hallucinations in scoring
        ),
    )
    
    return response.text

# 3. Execution Block
if __name__ == "__main__":
    # Sample Target Job Description (An AI Engineer / GenAI Developer Internship spec)
    target_jd = """
    We are seeking an AI Engineer Intern with strong Python development skills and conceptual ML knowledge. 
    Key Responsibilities:
    - Build and scale production-ready application pipelines using LLM APIs (Gemini, OpenAI).
    - Design and optimize retrieval-augmented generation (RAG) pipelines using vector databases like ChromaDB or Pinecone.
    - Implement structured data extraction via Pydantic frameworks.
    - Containerize microservices using Docker for cloud environment deployment.
    Nice to have: Experience with FastAPI, LangChain, or LangGraph workflow orchestration layers.
    """
    
    try:
        evaluation_json = evaluate_candidate("parsed_resume.json", target_jd)
        print("\n--- RESUME GAP EVALUATION REPORT ---")
        print(evaluation_json)
        
        # Save evaluation result to disk
        with open("evaluation_report.json", "w") as f:
            f.write(evaluation_json)
        print("\nSaved assessment report to 'evaluation_report.json'")
        
    except Exception as e:
        print(f"An evaluation error occurred: {e}")