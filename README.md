# Northstar Advisory

Research-to-Client Communication Agent

## Overview

An AI agent that transforms approved technical research
into professional stakeholder communications while
preserving conclusions, risks, caveats, and assumptions.

## Features

- Research document uploads
- Audience-specific communication
- Four communication formats
- RAG using FAISS and OpenAI embeddings
- Readability and caveat assessment
- Side-by-side communication review

## Tools

- readability_score
- check_caveats
- replace_jargon
- get_audience_profile

## How to Run

1. Install dependencies:
   pip install -r requirements.txt

2. Configure OPENAI_API_KEY in .streamlit/secrets.toml.

3. If necessary, build the vector database:
   python build_rag.py

4. Launch the application:
   streamlit run app.py

All generated communications require human review.
