from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(override=True)

# LLM model for generating responses
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# Prompt template with a single input variable
prompt = PromptTemplate(
    template="Generate 5 interesting fact about {topic}",
    input_variables=['topic']
)

# Converts model output to string
parser = StrOutputParser()

# RunnableSequence: pipe operator chains components together in sequence
chain = prompt | model | parser

result = chain.invoke({'topic':'bamboo'})

print(result)

# Visualize the chain structure
chain.get_graph().print_ascii()