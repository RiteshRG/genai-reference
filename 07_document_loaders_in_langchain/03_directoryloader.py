"""
DirectoryLoader
---------------

Definition:
DirectoryLoader is a LangChain document loader used to load multiple
documents/files from a directory (folder).

Why use it?
Instead of creating a separate loader for every file, DirectoryLoader
can load multiple files from a folder automatically.

Glob Pattern:
Used to specify which files to load.

    "*.txt"       -> .txt files in the current directory
    "**/*.txt"    -> .txt files in all subdirectories
    "**/*.pdf"    -> all PDF files recursively
    "**/*"        -> all files recursively

Use Cases:
- Loading multiple documents from a folder
- Loading documents for RAG applications
- Creating a knowledge base from multiple files
- Processing a large collection of documents

Advantages:
- Loads multiple files automatically
- Supports subdirectories
- Reduces repetitive code

Limitations:
- Need the appropriate loader for the file type
- One loader may not handle different file types
- Loading many files can take more time/memory

Remember:
    TextLoader      -> Single file
    DirectoryLoader -> Multiple files

Output:
DirectoryLoader returns a list of LangChain Document objects.

    docs[0].page_content -> Document text
    docs[0].metadata     -> File/source information
"""

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader

# DirectoryLoader automatically loads all matching files from a directory
# Parameters:
#   - path: the directory to search
#   - glob: file pattern (e.g., '*.pdf' for all PDFs)
#   - loader_cls: the loader to use for each file (e.g., PyPDFLoader for PDFs)
loader = DirectoryLoader(
    path='books',
    glob='*.pdf',          # Load all .pdf files in the 'books' directory
    loader_cls=PyPDFLoader  # Use PyPDFLoader to process each PDF
)

# load() loads all matching documents from all matched files
# Returns: A flat list of all Document objects from all files
docs = loader.load()

# Total number of Document objects
# Note: This is the total count across all files!
# (Example: 10 PDFs × ~64 pages each = 641 documents total)
print(len(docs))  # Output: 641 documents

# Get the character count of a specific document's content
print(len(docs[44].page_content))  # Length of the 45th document's text

