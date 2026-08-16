"""
PyPDFLoader

PyPDFLoader is a document loader in LangChain used to load content from PDF files and
convert each page into a Document object.

Document(page_content="Text from page 1", metadata={"page": 0, "source": "file.pdf"}),
Document(page_content="Text from page 2", metadata=["page": 1, "source": "file.pdf"}),

Limitations:
. It uses the PyPDF library under the hood - not great with scanned PDFs or complex
layouts.
"""

from langchain_community.document_loaders import PyPDFLoader

# PyPDFLoader is used for standard, text-based PDFs
# Note: Each page becomes a separate Document object in the list
loader = PyPDFLoader("dl-curriculum.pdf")

# load() loads all pages at once into memory
# Returns: List of Document objects, one per page
docs = loader.load()

# Display all documents loaded from the PDF
print(docs)

# Total number of Document objects (equals the number of PDF pages)
print(len(docs))  # Output: 23 (because this PDF has 23 pages)

# Extract text content from the first page
print(docs[0].page_content)

# Extract metadata from the first page
# Metadata includes: source file path, page number (0-indexed)
print(docs[0].metadata)  # Example: {'source': 'dl-curriculum.pdf', 'page': 0}


# ============================================================================
# When to Use PyPDFLoader vs Other PDF Loaders
# ============================================================================
# Use PyPDFLoader when:
#   ✓ Simple, text-based PDFs (most common case)
#   ✓ Clean formatting and readable text
#   ✓ Performance is important (fast extraction)
#
# PyPDFLoader limitations - Use alternatives when:
#   ✗ Scanned/image-based PDFs → Use UnstructuredPDFLoader or AmazonTextractPDFLoader
#   ✗ Complex layouts/tables  → Use PDFPlumberLoader for better table extraction
#   ✗ Need to preserve layout  → Use PyMuPDFLoader (retains position/formatting)
#   ✗ Advanced structure needs → Use UnstructuredPDFLoader for complex documents
#
# Quick Reference:
#   PyPDFLoader          → Fast, simple text extraction
#   PDFPlumberLoader     → Good for tables and structured data
#   UnstructuredPDFLoader → Complex layouts, images, scanned PDFs
#   AmazonTextractPDFLoader → AWS-powered extraction (OCR support)
#   PyMuPDFLoader        → Layout preservation, element positioning

