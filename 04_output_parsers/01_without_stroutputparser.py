
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv(override=True)

# Initialize the LLM (Language Model) with Groq provider
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7  # Controls creativity: 0=deterministic, 1=random
)

# 1st prompt - detailed report
# PromptTemplate: Creates a reusable template with placeholders (e.g., {topic})
# input_variables: Specifies which variables will be replaced when we call invoke()
template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"]
)

# 2nd prompt - summary in 5 lines
template2 = PromptTemplate(
    template="Write a 5 line summary on the following.\n{text}",
    input_variables=["text"]
)

# invoke() fills in the placeholders and returns a formatted string prompt
prompt1 = template1.invoke({"topic": "black hole"})

# model.invoke() sends the prompt to the LLM and returns a response object
# result1 is an AIMessage object; result1.content contains the actual text response
result1 = model.invoke(prompt1)

print("----- REPORT -----")
print(result1.content,"\n\n")

# Feed the first result directly into the second prompt template
# This is a manual chaining approach (without using LangChain's pipe operator)
prompt2 = template2.invoke({"text": result1})

# Get the summary from the model
result2 = model.invoke(prompt2)

print("----- SUMMARY -----")
print(result2.content)  # Extract the text content from the response object
