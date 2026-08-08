# This example runs an embedding model locally for semantic search and retrieval tasks.
from langchain_huggingface import HuggingFaceEmbeddings

# A local cache folder keeps the downloaded sentence-transformer model available offline.
embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2", cache_folder = "C:/Users/Ritesh gawade/OneDrive/Desktop/MSC AI/Gen_AI/langchain_models/AI_Models/HuggingFace")

text = 'Delhi is the capital of India'

documents = [
    "Delhi is the capital of India.",
    "Mumbai is the financial capital of India.",
    "Bengaluru is known as the Silicon Valley of India."
]

def gen_embedd(text, text_type):
    # Embedding documents and queries uses the same underlying model but different helper methods.
    if text_type == "documents":
        vector = embeddings.embed_documents(text) # for documents
    else:
        vector = embeddings.embed_query(text) # for text
    return vector


vector = embeddings.embed_query(text)

# The helper function is used here to show how document embeddings are produced in bulk.
print(str(gen_embedd(documents, "documents")))
print("**********************")
print(str(len(gen_embedd(documents, "documents"))))


""""
#use Hugging face server to run

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpointEmbeddings

load_dotenv()

embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2"
)

vector = embeddings.embed_query("Delhi is the capital of India")

print(len(vector))
print(vector[:5])
"""