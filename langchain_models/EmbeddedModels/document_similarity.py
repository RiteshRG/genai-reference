# This script shows how embeddings can be used for semantic similarity search in a simple retrieval workflow.
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

# The embedding model converts each document into a dense vector representation for comparison.
embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2", cache_folder = "C:/Users/Ritesh gawade/OneDrive/Desktop/MSC AI/Gen_AI/langchain_models/AI_Models/HuggingFace")

documents = [
    "Sachin Tendulkar is known as the Master Blaster and is one of the greatest batsmen in cricket history.",
    
    "Virat Kohli is a former captain of the Indian cricket team and is famous for his consistency across all formats.",
    
    "MS Dhoni led India to victory in the 2007 T20 World Cup, the 2011 Cricket World Cup, and the 2013 Champions Trophy.",
    
    "Rohit Sharma is known for his elegant batting style and holds the record for the highest individual score in One Day Internationals.",
    
    "Jasprit Bumrah is one of the world's best fast bowlers and is known for his unique bowling action and yorkers.",
    
    "Ravindra Jadeja is an all-rounder who contributes with batting, bowling, and exceptional fielding.",
    
    "Kapil Dev captained India to its first Cricket World Cup victory in 1983.",
    
    "Rahul Dravid is known as 'The Wall' because of his solid defensive batting technique.",
    
    "Anil Kumble is India's highest wicket-taking spinner in Test cricket and took all ten wickets in a Test innings against Pakistan.",
    
    "Yuvraj Singh played a crucial role in India's 2011 World Cup victory and famously hit six sixes in an over during the 2007 T20 World Cup."
]

query = "Tell me about best player from indian cricket team"

doc_embeddinds = embeddings.embed_documents(documents)

query_embeddings = embeddings.embed_query(query)

# Cosine similarity measures how closely the query vector matches each document vector.
similarity_scores = cosine_similarity([query_embeddings],doc_embeddinds)[0] # pass query emb 1st then documents emb. || and both must be 2D

"""
print(similarity_scores)
O/P
[[0.50255587 0.7733363  0.39117667 0.4799144  0.37504908 0.37442354 0.40873279 0.42551207 0.37030717 0.45960046]]

# There are 10 documents in the list, so embed_documents() generates
# one embedding vector for each document. Therefore, len(vectors) == 10.
"""

# Sorting the similarity values allows us to identify the closest matching document.
sorted_score = sorted(list(enumerate(similarity_scores)), key=lambda x:x[1]) # Create (document_index, similarity_score) pairs and sort them by similarity score.

index, score = sorted_score[-1]

print("****************")
print(query)
print(documents[index])
print(f"similarity score is: {score}")


