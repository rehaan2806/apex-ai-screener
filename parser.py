import os
from typing import List, Optional
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv
import pymupdf4llm

# 1. Load our secure API credentials
load_dotenv()

# 2. Define the exact structural blueprint using Pydantic
class ExperienceItem(BaseModel):
    company: str = Field(description="Name of the company or organization")
    role: str = Field(description="Job title or position held")
    duration: str = Field(description="Time period of employment, e.g., July 2025 - Present")
    responsibilities: List[str] = Field(description="Key bullet points detailing impact and tasks achieved")

class AcademicItem(BaseModel):
    institution: str = Field(description="Name of the school, college, or university")
    degree: str = Field(description="Degree or certification earned, e.g., B.Tech in IT")
    timeline: str = Field(description="Years attended or completion date")
    score: Optional[str] = Field(None, description="GPA, percentage, or classification if available")

class ResumeSchema(BaseModel):
    candidate_name: str = Field(description="Full name of the candidate")
    email: str = Field(description="Contact email address")
    phone: Optional[str] = Field(None, description="Contact phone number")
    skills: List[str] = Field(description="Core technical languages, frameworks, databases, or tools listed")
    work_history: List[ExperienceItem] = Field(description="List of professional or project experiences")
    education: List[AcademicItem] = Field(description="List of academic qualifications")

# 3. Execution Pipeline Function
def extract_structured_resume(pdf_path: str):
    # Initialize the official Gemini Client
    # It automatically fetches GEMINI_API_KEY from your .env file
    client = genai.Client()
    
    print(f"Reading layout from {pdf_path}...")
    markdown_text = pymupdf4llm.to_markdown(pdf_path)
    
    print("Sending structured context to Gemini Engine...")
    
    # Constructing the structural call
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=f"Analyze the following raw resume content and extract all relevant fields accurately:\n\n{markdown_text}",
        config=types.GenerateContentConfig(
            # This forces the model to respond *only* with data that matches our blueprint
            response_mime_type="application/json",
            response_schema=ResumeSchema,
            temperature=0.1, # Keep creativity low for strict extraction accuracy
        ),
    )
    
    return response.text

# 4. Local Execution Test Block
if __name__ == "__main__":
    # Replace with your actual file name
    target_resume = "Rehaan_Shaikh_Resume.pdf" 
    
    if not os.getenv("GEMINI_API_KEY"):
        print("CRITICAL ERROR: GEMINI_API_KEY missing from your .env file!")
    else:
        try:
            structured_json = extract_structured_resume(target_resume)
            print("\n--- STRATEGIC STRUCTURAL EXTRACTION SUCCESSFUL ---")
            print(structured_json)
            
            # Save the parsed structure to disk for Step 3
            with open("parsed_resume.json", "w") as f:
                f.write(structured_json)
            print("\nSaved output structural model to 'parsed_resume.json'")
            
        except Exception as e:
            print(f"An execution error occurred: {e}")