import pymupdf4llm

# Replace with your actual resume filename inside the folder
resume_file = "Rehaan_Shaikh_Resume.pdf" 

print("Processing resume layout...")

# Convert the layout cleanly into Markdown formatting
markdown_content = pymupdf4llm.to_markdown(resume_file)

print("\n--- EXTRACTION SUCCESSFUL (FIRST 1000 CHARACTERS) ---")
print(markdown_content[:1000])
print("------------------------------------------------------")