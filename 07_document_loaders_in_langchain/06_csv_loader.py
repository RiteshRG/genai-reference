"""
CSVLoader

CSVLoader is a document loader used to load CSV (Comma-Separated Values) files into
LangChain Document objects. By default, each row becomes a separate Document.

Use Case:
    - Loading structured data (tables) from CSV files
    - Converting tabular data into a format suitable for LLMs
    - Building RAG pipelines with structured datasets
    - Question-answering over tabular data

Key Concepts:
    - One Document per row: Each CSV row becomes a Document object
    - page_content: Contains all column values for that row as a formatted string
    - metadata: Contains the source file path and optionally row index
    - Column names are included in the formatted output for context

When to Use:
    ✓ You have CSV data to load into LangChain
    ✓ You want to query tabular data with an LLM
    ✓ You need structured data in Document format

Limitations:
    - Each row is one Document (can result in many documents for large CSVs)
    - No built-in support for nested structures
    - Consider lazy_load() for very large CSV files to manage memory
"""

from langchain_community.document_loaders import CSVLoader

# Create a CSV loader pointing to the CSV file
loader = CSVLoader(file_path='Social_Network_Ads.csv')

# load() reads the CSV and converts each row to a Document object
# Returns: A list of Document objects (one per row)
data = loader.load()

# Number of documents = number of rows in the CSV
#print(len(data))  # Shows total row count

# Inspect the first row as a Document object
# Output format:
# Document(
#   page_content='column1: value1, column2: value2, column3: value3, ...',
#   metadata={'source': 'Social_Network_Ads.csv', 'row': 0}
# )
#print(data[0])

