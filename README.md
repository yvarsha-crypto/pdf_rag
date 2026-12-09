# Pdf rag model

## requirements.txt
-- In the requirements.txt there are some of the libraries which are required for the rag model
-- Install all the requirements using : pip install -r rquirements.txt

## ingestion pipeline
-- in this pipeline the pdf files are loaded then chunking process will be proceeded and the chunks were embedded and stored into the chroma db. 

## history aware generation
-- in this file the data is fetched from the chroma db using the cosine similarity, and using those retrieved data the llm model organize and give the answer.

## Setup
-- create the .env file with
  - hf_token and google_api_key

-- commands
  - windows(creating virtual environment): python -m venv .venv
  - activating venv: venv\Scripts\activate.bat

## running python files
  - python ingestion_pipeline.py
  - python history_aware_generation.py 
