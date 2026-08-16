# ============================================================
# DOCUMENT-STRUCTURE-BASED TEXT SPLITTER
# ============================================================
#
# Definition:
# Splits a document according to its document-specific structure,
# such as headings, sections, paragraphs, tables, pages, etc.
#
# Key Idea:
# Different document formats have different structures, so the
# splitting hierarchy changes depending on the document type.
#
# Examples of hierarchy:
#
# Markdown:
# Document
#   └── # Heading
#        └── ## Subheading
#             └── ### Subheading
#                  └── Paragraph
#
# HTML:
# Document
#   └── <h1>
#        └── <h2>
#             └── <p>
#
# Code:
# File
#   └── Class
#        └── Method / Function
#             └── Code statements
#
# Generic RecursiveCharacterTextSplitter:
# Paragraph
#   ↓
# Line
#   ↓
# Word
#   ↓
# Character
#
# Document-structure-based splitters use the document's own
# structure to decide where meaningful boundaries exist.
#
# Why use it?
# - Preserves document hierarchy and context.
# - Keeps related content together.
# - Produces better chunks for RAG and document retrieval.
#
# Important:
# It is NOT simply the same as RecursiveCharacterTextSplitter.
# RecursiveCharacterTextSplitter uses generic separators, while
# document-specific splitters understand the structure of a
# particular format.
#
# Examples in LangChain:
#
# MarkdownHeaderTextSplitter
# → Splits Markdown using headers.
#
# HTMLHeaderTextSplitter
# → Splits HTML using header tags.
#
# ============================================================

from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

code = """
class Calculator:
    def __init__(self):
        self.name = "Calculator"

    def add(self, a, b):
        result = a + b
        return result

    def subtract(self, a, b):
        result = a - b
        return result


class AdvancedCalculator(Calculator):
    def multiply(self, a, b):
        result = a * b
        return result

    def divide(self, a, b):
        if b == 0:
            return None
        return a / b
"""

md = """
# LangChain

LangChain is a framework for building applications with Large Language Models.

## Text Splitters

Text splitters divide large documents into smaller chunks.

### Character Text Splitter

CharacterTextSplitter splits text based on a fixed character length.

### Recursive Character Text Splitter

RecursiveCharacterTextSplitter tries different separators to preserve the structure of the text.

## RAG

Retrieval-Augmented Generation retrieves relevant information from a knowledge base.

### Document Retrieval

Documents are split into chunks and converted into embeddings.

### Context Generation

The retrieved chunks are provided to the LLM as context.

# Python

Python is widely used for building Generative AI applications.

## Libraries

Python has many libraries for working with AI and machine learning.

### LangChain

LangChain provides tools for building LLM-powered applications.

### LangGraph

LangGraph can be used to build stateful and agentic applications.
"""

   
# ==== LANGUAGE-SPECIFIC SPLITTING EXAMPLE ====
#
# RecursiveCharacterTextSplitter.from_language() creates a splitter
# with separator hierarchy optimized for a specific programming language.
#
# Why language-specific splitting?
# Different languages have different meaningful boundaries:
# - Python: Class definitions, function definitions, loops, blocks
# - JavaScript: Function declarations, object literals
# - Java: Class/method definitions with specific indentation rules
# - Markdown: Headers, paragraphs
#
# Generic hierarchy (paragraphs → lines → words → chars) is not ideal
# for CODE because code has semantic blocks like:
#   Class
#     └── Method
#           └── Function body
#           └── If blocks
#           └── Loops
#
# Language-specific splitters understand these code-specific structures.

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,  # Optimizes separators for Python code
    chunk_size = 100,          # Target chunk size in characters
    chunk_overlap=0,           # No overlap between chunks
)

# The PYTHON language preset uses separators tailored for Python:
# Typically: ["\nclass ", "\ndef ", "\n\n", "\n", " ", ""]
#
# This hierarchy tries to:
# 1. Keep class definitions intact (splits before 'class')
# 2. Keep function definitions intact (splits before 'def')
# 3. Then try paragraph breaks, line breaks, word boundaries, characters
#
# This is MUCH better than generic RecursiveCharacterTextSplitter
# for code because it respects code structure and semantics.
#
# When chunking the Markdown example (`md` variable):
# - Markdown headers (#, ##, ###) are semantic boundaries
# - Content under a header logically belongs together
# - Language-specific splitting helps preserve this logical structure
#
# WARNING: In this example, we're using Language.PYTHON on Markdown,
# which is mixing language types. This is just for demonstration.
# For Markdown, you should use MarkdownHeaderTextSplitter instead
# (from langchain_text_splitters import MarkdownHeaderTextSplitter).

chunks = splitter.split_text(md)

print(len(chunks))      # Number of chunks created
print(chunks[0])        # First chunk (shows how the Markdown was split)