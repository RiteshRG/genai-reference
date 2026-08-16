# ============================================================
# STRUCTURE-BASED TEXT SPLITTER
# ============================================================
#
# Definition:
# Splits a document according to its natural structure
# (headings, sections, paragraphs, sentences, etc.) instead
# of splitting only by a fixed character length.
#
# IMPORTANT HIERARCHY:
# Document
#   └── Headings / Sections
#         └── Paragraphs
#               └── Sentences
#                     └── Words
#
# The splitter tries to split at a higher-level boundary first
# and moves to a lower level only when necessary.
#
# Example:
# Document
#   → Chapter
#      → Section
#         → Paragraph
#            → Sentence
#
# In LangChain, RecursiveCharacterTextSplitter follows a
# similar separator hierarchy:
#
# "\n\n"  → paragraph boundary
# "\n"    → line boundary
# " "     → word boundary
# ""      → character boundary
#
# It tries the separators from top to bottom and splits further
# only when the chunk is larger than the specified chunk_size.
#
# Why use it?
# - Preserves the natural meaning and context of text.
# - Produces more meaningful chunks for LLMs and RAG.
#
# Pros:
# - Better context preservation than blindly splitting by length.
# - Respects document structure as much as possible.
#
# Cons / Limitations:
# - Chunks may not have exactly the same size.
# - A poorly structured document may not split optimally.
#
# Use Cases:
# - RAG applications
# - Markdown / HTML documents
# - Articles and technical documentation
# - PDFs and structured text
# - Preparing documents for embeddings and vector databases
#
# Example:
# from langchain_text_splitters import RecursiveCharacterTextSplitter
#
# text_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=500,
#     chunk_overlap=50
# )
#
# ============================================================
# Example of how RecursiveCharacterTextSplitter works:
#
# Suppose we have 2 paragraphs:
#
# Paragraph 1:
# "LangChain is a framework for building applications with
# Large Language Models. It provides tools for prompts and
# document processing."
#
# Paragraph 2:
# "Text splitters divide large documents into smaller chunks.
# These chunks are useful for embeddings and RAG applications."
#
# Suppose:
# chunk_size = 100
#
# The splitter tries separators in this order:
#
# "\n\n"  → Paragraph
#    ↓
# "\n"    → Line
#    ↓
# " "     → Word
#    ↓
# ""      → Character
#
# TREE:
#
# Full Document
# │
# ├── Paragraph 1
# │      │
# │      └── Size > 100 → Split further
# │             │
# │             └── Try "\n" → no suitable split
# │                    │
# │                    └── Try " " → split at word boundary
# │
# └── Paragraph 2
#        │
#        └── Size <= 100 → NO SPLIT
#
# Why?
# The splitter first tries to keep complete paragraphs together.
# If a paragraph is too large, it moves down the hierarchy and
# tries to split it at a line, word, or character boundary.
#
# Key idea:
# "Split as high in the hierarchy as possible, and only go
# lower when the chunk is too large."

from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Space exploration has led to incredible scientific discoveries. From landing on the Moon to exploring Mars, humanity continues to push the boundaries of what's possible beyond our planet.

These missions have not only expanded our knowledge of the universe but have also contributed to advancements in technology here on Earth. Satellite communications, GPS, and even certain medical imaging techniques trace their roots back to innovations driven by space programs.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 100,        # Target chunk size in characters
    chunk_overlap = 0,       # Overlap between consecutive chunks (no overlap in this example)
)

# ==== HOW RECURSIVECHARACTERTEXTSPLITTER WORKS ====
#
# 1. Default separator hierarchy (if not specified):
#    ["\n\n", "\n", " ", ""]
#
# 2. The splitter processes the text using these separators in order:
#    Step 1: Try to split by "\n\n" (paragraph breaks)
#            → If chunk fits (≤ chunk_size), keep it
#            → If chunk > chunk_size, move to next separator
#    Step 2: Try to split by "\n" (line breaks)
#            → Same logic as above
#    Step 3: Try to split by " " (word boundaries)
#            → Preserves words without breaking them
#    Step 4: Split by "" (character level - last resort)
#            → Only used if all else fails
#
# 3. Philosophy:
#    "Keep chunks as large as possible while respecting natural boundaries."
#    This preserves context much better than blindly splitting by character count.
#
# EXECUTION EXAMPLE:
#
# Input text has 2 paragraphs separated by "\n\n".
# First paragraph is ~180 characters (exceeds chunk_size=100).
# Second paragraph is ~150 characters (also exceeds chunk_size=100).
#
# Splitting process:
#   Full Text
#   │
#   ├─ Split by "\n\n" → [Paragraph 1 (~180 chars), Paragraph 2 (~150 chars)]
#   │
#   ├─ Paragraph 1 is > 100 → need to split further
#   │  └─ Try "\n" → no line breaks in this paragraph
#   │     └─ Try " " → split at word boundaries
#   │        Results in chunks like: ["Space exploration has led to...", 
#   │                                  "incredible scientific discoveries..."]
#   │
#   └─ Paragraph 2 is > 100 → similar splitting happens
#      Results in chunks respecting word boundaries
#
# Output: Multiple chunks, each ≤ 100 characters, all preserving complete words.
#
# Benefits:
# - No words broken mid-word
# - Natural paragraph/sentence/word structure preserved
# - Better semantic coherence than CharacterTextSplitter
# - More suitable for RAG and document embeddings

# perform the split
chunks = splitter.split_text(text)

print(len(chunks))    # Number of chunks created
print(chunks)         # List of chunk strings