# **Length-Based Text Splitter**
#
# Definition:
# Splits large text into smaller chunks based on a fixed length
# such as number of characters or tokens.
#
# Why use it?
# - LLMs have limited context windows.
# - Makes large documents easier to process.
# - Useful for embeddings, vector databases, and RAG.
#
# Pros:
# - Simple and easy to implement.
# - Gives control over chunk size and overlap.
# - Useful for processing large documents.
#
# Cons / Limitations:
# - May split sentences or words at inappropriate places.
# - Can lose the natural context/meaning of the text.
# - Choosing the wrong chunk size can affect retrieval quality.
#
# Use Cases:
# - RAG applications
# - Document processing
# - Text embeddings
# - Vector databases
# - Processing large PDFs, books, and articles
#
# Example in LangChain:
# from langchain_text_splitters import CharacterTextSplitter


from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders  import PyPDFLoader 

loader = PyPDFLoader('dl-curriculum.pdf')

docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size = 100,  # Maximum number of characters in each chunk
    chunk_overlap=0,   # No overlap - chunks don't repeat content from previous chunks
    separator=''       # Use empty string: splits purely by character count (no regard for word/line boundaries)
)

# ==== IMPORTANT PARAMETERS ====
#
# chunk_size = 100:
# Controls the MAXIMUM number of characters in each chunk.
# Setting it too low (e.g., 50) creates many small chunks → context loss.
# Setting it too high (e.g., 5000) may exceed LLM context limits.
# Typical range: 500-2000 characters depending on the LLM.
#
# Example with chunk_size=10:
#   Input: "ABCDEFGHIJKLMNOPQRST"
#   Output: ["ABCDEFGHIJ", "KLMNOPQRST"]
#
# chunk_overlap = 0:
# Number of characters repeated between consecutive chunks.
# Helps preserve context at chunk boundaries.
# Without overlap, critical information at boundaries can be lost.
#
# Example with chunk_size=10, chunk_overlap=3:
#   Chunk 1: "ABCDEFGHIJ"
#   Chunk 2: "HIJKLMNOQR"
#            ^^^-- these 3 chars (H-I-J) are repeated from Chunk 1
#
# Why use overlap?
# When a sentence is split across two chunks, overlap ensures both chunks
# contain enough context. This is critical for RAG and semantic search.
#
# Trade-off for chunk_overlap:
# - More overlap = better context preservation but more duplicate data
# - Less overlap = less redundancy but potential context loss at boundaries
# - Good starting point: 10–20% of chunk_size
#   Example: chunk_size=100 → chunk_overlap=20 (20% overlap recommended)
#
# separator = '':
# Defines where the splitter prefers to split the text.
# '' (empty string) → splits purely by character count, ignores words/lines
# This means a word can be split in the middle, which is BAD for readability.
# Better alternatives:
#   separator = '\n\n' → split at paragraph boundaries first
#   separator = '\n'   → split at line breaks
#   separator = ' '    → split at word boundaries
# CharacterTextSplitter does NOT handle hierarchy like RecursiveCharacterTextSplitter does.
# Use RecursiveCharacterTextSplitter for better, more meaningful chunks.

result = splitter.split_documents(docs)

print(result[0].page_content) # 1st chunk content

print(result[0].metadata) # 1st chunk metadata