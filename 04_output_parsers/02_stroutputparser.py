
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
# StrOutputParser: Extracts just the string content from the model response
# Without a parser, model.invoke() returns an AIMessage object; parser converts it to plain text


load_dotenv(override=True)

# Initialize the LLM
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# 1st prompt - detailed report
template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"]
)

# 2nd prompt - summary in 5 lines
template2 = PromptTemplate(
    template="Write a 5 line summary on the following.\n{text}",
    input_variables=["text"]
)

# Create StrOutputParser instance
# StrOutputParser automatically extracts .content from model responses
parser = StrOutputParser()

# forming a chain (pipeline) using the pipe operator |
# Flow: prompt1 → model → extract string → prompt2 → model → extract string
# The pipe operator automatically connects components and passes output as input to the next component
chain = template1 | model | parser | template2 | model | parser

# invoke() the entire chain with the initial input variable
# The result is now a plain string (not an AIMessage object) because StrOutputParser extracted it
result = chain.invoke({'topic': 'black hole'})

print(result)