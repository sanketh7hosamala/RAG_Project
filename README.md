# RAG_Project
This RAG project was implemented as a learning exercise using Langgraph. The objective of the project is to read candidate information from VoyageAI and scrape information from their Linkedin profile using FireCrawlLoader and save it in a ChromaDB. The model is then connected to an LLM to run queries on the Candidate over command line. The entire project was built using LangGraph module in Python

## Setup

1. Install Python 3.13 or newer.
2. Authenticate with set ANTHROPIC_API_KEY, VOYAGE_API_KEY, FIRECRAWL_API_KEY in your environment or in a .env file in this directory:

   ```text
      ANTHROPIC_API_KEY = your-key
      VOYAGE_API_KEY = your-key2
      FIRECRAWL_API_KEY = your-key3
      ```

## Run

 Start the agent from its directory using

   ```text
   python RAG_Project-candidate_selection_001.py
   ```
