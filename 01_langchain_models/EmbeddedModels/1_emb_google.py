# Embeddings convert text into numeric vectors that can be compared semantically in retrieval systems.
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
import os

# Loading environment variables keeps the provider credentials available without hard-coding them.
load_dotenv()

# Ensure your API key is set in your .env file as GOOGLE_API_KEY
# or set it manually here for testing:
# os.environ["GOOGLE_API_KEY"] = "your-api-key-here"

# The embedding model produces a compact vector representation suitable for similarity search.
embeddings = GoogleGenerativeAIEmbeddings(
    model="text-embedding-004", # Changed from 005 to 004
    dimensions=32               # 004 supports custom dimensions (Matryoshka)
)

try:
    # Embedding a single query helps demonstrate how text is represented numerically.
    result = embeddings.embed_query("Delhi is the capital of India")
    print(f"Length of embedding: {len(result)}")
    print(f"First 5 values: {result[:5]}")
except Exception as e:
    print(f"An error occurred: {e}")