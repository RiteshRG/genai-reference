"""
TextLoader

TextLoader is a simple and commonly used document loader in LangChain that reads plain text
(.txt) files and converts them into LangChain Document objects.

Use Case

. Ideal for loading chat logs, scraped text, transcripts, code snippets, or any plain text data
into a LangChain pipeline.

Limitation

. Works only with .txt files

"""


from langchain_community.document_loaders import TextLoader

# TextLoader creates a loader instance for a single .txt file
# encoding='utf-8' ensures proper character encoding when reading the file
loader = TextLoader('cricket.txt', encoding='utf-8')

# load() method loads all content into memory as a list of Document objects
# For small text files, this is simple and efficient
docs = loader.load()

# Each Document object contains:
#   - page_content: the actual text content from the file
#   - metadata: a dictionary with file info (source path, etc.)
# Output example:
# print(docs)
# [
#   Document(
#     page_content="The actual text content from cricket.txt",
#     metadata={"source": "cricket.txt"}
#   )
# ]

# Each .txt file is typically loaded as a single Document object
print(len(docs))  # Output: 1 (one document for this file)

# Access the first document from the list
#print(docs[0])  # Prints the entire Document object

# Extract metadata (file source, path info, etc.)
#print(docs[0].metadata)

# Extract just the text content from the Document
#print(docs[0].page_content)

# ============================================================================
# EXAMPLE: Building a Chain with Document Loader + LLM for Summarization
# ============================================================================
# This demonstrates how to load a document and use it in a LangChain chain
# to perform a task (in this case, summarizing a poem)

from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()  # Load environment variables (API keys, etc.)

model = ChatGroq(model='llama-3.3-70b-versatile')

# Define a prompt template with a placeholder for the poem text
prompt = PromptTemplate(
    template="Write a small summary for the following poem - \n {poem}",
    input_variables=['poem']  # Variable to be filled when invoking the chain
)

# StrOutputParser converts the model's output to a string
parser = StrOutputParser()

# The chain pipes: PromptTemplate → ChatGroq → StrOutputParser
# This creates a reusable pipeline for processing text
chain = prompt | model | parser

# Invoke the chain with the document's page content
# docs[0].page_content extracts the actual text from the loaded Document
result = chain.invoke({'poem': docs[0].page_content})

print(result)

"""
Useing Runnablelambda

# Function to load document
def load_document(file_path):
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()
    return docs[0].page_content


# Convert function into Runnable
loader_runnable = RunnableLambda(load_document)


# Create chain
chain = (
    loader_runnable
    | (lambda text: {"poem": text})
    | prompt
    | model
    | parser
)


# Invoke chain
result = chain.invoke("cricket.txt")

print(result)
"""