"""
load() vs lazy_load()
---------------------

load()
    -> Eager loading: loads all documents at once.
    -> Returns a list of Document objects.
    -> All documents are loaded into memory immediately.
    -> Best for a small number of documents.

lazy_load()
    -> Lazy loading: loads documents on demand, one at a time.
    -> Returns a generator of Document objects.
    -> Does not load all documents into memory at once.
    -> Best for large files or many documents.
    -> Useful for streaming processing such as chunking or embedding.

Simple difference:

    load()       -> Load everything at once
    lazy_load()  -> Load documents one by one as needed

Example:

    docs = loader.load()

    for doc in loader.lazy_load():
        print(doc.page_content)
"""

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader

loader = DirectoryLoader(
    path='books',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

# ============================================================================
# Using load() - Eager Loading (Load All At Once)
# ============================================================================
# load() loads all documents into memory immediately
# Returns: A complete list of all Document objects
# Best for: Small to medium datasets that fit in memory

docs = loader.load()

# Warning: With many large documents, this can consume significant memory
# and take time to complete. Use lazy_load() for very large datasets.

for doc in docs:
    print(doc.metadata)  # Access metadata for each document


# ============================================================================
# Using lazy_load() - Lazy Loading (Load One At A Time)
# ============================================================================
# lazy_load() returns a generator that yields documents one at a time
# Returns: A generator/iterator (not a list)
# Best for: Large datasets, streaming processing, memory-constrained environments

docs = loader.lazy_load()

# Documents are loaded on-demand as you iterate
# Much more memory-efficient for large document sets
# Useful for: chunking, embedding, or processing documents sequentially

for doc in docs:
    print(doc.metadata)  # Access metadata for each document as it's loaded