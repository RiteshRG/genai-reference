# ============================================================
# SEMANTIC-BASED TEXT SPLITTER
# ============================================================
#
# Definition:
# Splits text based on changes in meaning rather than fixed
# character/token length.
#
# How does it understand meaning?
# It does NOT understand meaning directly.
# It uses an EMBEDDING MODEL to convert sentences into vectors.
#
# Sentence → Embedding Vector → Compare Similarity → Find
# semantic change → Create a new chunk
#
# Similar sentences → Same chunk
# Different meaning → New chunk
#
# Example:
# "Python is a programming language."
# "Python is widely used in AI."
#        ↓ similar embeddings
#        ↓
#     Same chunk
#
# "Mumbai is a major city in India."
#        ↓ different embedding
#        ↓
#     New chunk
#
# Important:
# - Requires an embedding model.
# - Chunk boundaries depend on semantic similarity.
# - Chunk size is NOT fixed/predictable.
# - More computationally expensive than basic text splitters.
# - Provided through langchain-experimental.
#
# Why use it?
# Useful when preserving semantic meaning is more important than
# maintaining equal-sized chunks, especially in RAG and search.
#
# LangChain:
# from langchain_experimental.text_splitter import SemanticChunker
#
# ============================================================



from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

sample = """
Farmers were working hard in the fields, preparing the soil and planting seeds for the next
season. The sun was bright, and the air smelled of earth and fresh grass. The Indian Premier
League (IPL) is the biggest cricket league in the world. People all over the world watch the
matches and cheer for their favourite teams.

Terrorism is a big danger to peace and safety. It causes harm to people and creates fear in
cities and villages. When such attacks happen, they leave behind pain and sadness. To fight
terrorism, we need strong laws, alert security forces, and support from people who care
about peace and safety.
"""

from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
    # This embedding model converts sentences into 384-dimensional vectors.
    # Similar sentences have similar vectors (small distance).
    # Different sentences have dissimilar vectors (large distance).
)

sample = """
Farmers were working hard in the fields, preparing the soil and planting seeds for the next
season. The sun was bright, and the air smelled of earth and fresh grass. The Indian Premier
League (IPL) is the biggest cricket league in the world. People all over the world watch the
matches and cheer for their favourite teams.

Terrorism is a big danger to peace and safety. It causes harm to people and creates fear in
cities and villages. When such attacks happen, they leave behind pain and sadness. To fight
terrorism, we need strong laws, alert security forces, and support from people who care
about peace and safety.
"""

text_splitter = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type = "standard_deviation",  # (Note: parameter name has a typo in the original code - should be "breakpoint", not "breadkpoint")
    breakpoint_threshold_amount=1
)

# ==== HOW SEMANTIC SPLITTING WORKS ====
#
# Unlike length-based and structure-based splitters that use static rules,
# semantic splitting uses EMBEDDINGS to understand meaning.
#
# Step 1: Split text into sentences
#         Input: "Farmers were working... The Indian Premier League..."
#         Output: ["Farmers were working hard...", "The sun was bright...", "The Indian Premier League...", ...]
#
# Step 2: Convert each sentence to a vector (embedding)
#         Each sentence → embedding model → 384-dimensional vector
#         Example:
#         - "Farmers were working..." → [0.2, -0.5, 0.1, ..., 0.3] (384 numbers)
#         - "The sun was bright..." → [0.1, -0.4, 0.2, ..., 0.25] (384 numbers)
#         - "The IPL is the biggest..." → [0.8, 0.2, -0.1, ..., 0.9] (384 numbers)
#
# Step 3: Calculate semantic distance between consecutive sentences
#         Distance = How different are the vectors?
#         Small distance = similar meaning (e.g., farming + weather)
#         Large distance = different meaning (e.g., farming + cricket)
#         Distance metric typically: cosine similarity or euclidean distance
#
# Step 4: Find breakpoints where distance exceeds threshold
#         Compare distance to breakpoint_threshold_amount
#         Large distance jump → Create chunk boundary (new chunk starts)
#
# Example with this sample:
#   Sentence 1: "Farmers were working..." → embedding vector A
#   Sentence 2: "The sun was bright..." → embedding vector B
#   Distance A-B: 0.15 (small) → Similar topic (farming, weather, nature)
#                                Keep in same chunk
#
#   Sentence 3: "The IPL is the biggest..." → embedding vector C
#   Distance B-C: 2.5 (large) → VERY different topic (nature → cricket)
#                               Create chunk boundary!
#
#   Sentence 4: "Terrorism is a danger..." → embedding vector D
#   Distance C-D: 2.8 (large) → VERY different topic (cricket → terrorism)
#                               Create another chunk boundary!
#
# ==== BREAKPOINT THRESHOLD PARAMETERS ====
#
# breakpoint_threshold_type = "standard_deviation":
# Instead of using a fixed distance value, this method:
# 1. Calculates distances between all consecutive sentences
# 2. Computes the MEAN and STANDARD DEVIATION of these distances
# 3. Creates breakpoints where distance > mean + (std_dev * breakpoint_threshold_amount)
#
# This is adaptive - works for different text types without tuning.
#
# breakpoint_threshold_amount = 1:
# Sets threshold to: mean + (1 × standard_deviation)
# - Amount = 0.5: More lenient, creates more chunks (0.5 × std_dev)
# - Amount = 1.0: Moderate, ~68% of sentences in same chunk (1.0 × std_dev)
# - Amount = 2.0: Strict, fewer chunks, only big semantic changes (2.0 × std_dev)
#
# ==== ADVANTAGES ====
# - Preserves semantic meaning (related content stays together)
# - Chunk boundaries occur at ACTUAL meaning changes
# - No need to manually tune chunk size
# - Better for RAG with semantic search
#
# ==== DISADVANTAGES & TRADE-OFFS ====
# - Chunk sizes are VARIABLE and UNPREDICTABLE
#   → Some chunks may be very small, others very large
#   → Can cause issues if downstream system expects uniform chunk size
#
# - Requires embedding model
#   → More computational cost than basic splitting
#   → Network/API calls if using remote embedding service
#   → Embedding model quality affects splitting quality
#
# - Slower than length-based or structure-based splitting
#   → Not suitable for real-time splitting of huge documents
#
# ==== WHEN TO USE ====
# - RAG systems where semantic accuracy is critical
# - When retrieving whole concepts/ideas is more important than uniform chunk size
# - Building search systems for semantic similarity
# - Content that has abrupt topic changes
#
# ==== WHEN NOT TO USE ====
# - Real-time, latency-critical applications
# - When uniform chunk size is required
# - Resources are limited (embedding models are expensive)
# - Unstructured or poorly written documents
#
# ==== IMPORTANT NOTE ====
# SemanticChunker is from langchain_experimental, meaning it's still under development
# and the API may change in future versions.

docs = text_splitter.create_documents([sample])

print(len(docs))    # Number of semantic chunks created
print(docs[0])      # First chunk (observe the semantic boundary)