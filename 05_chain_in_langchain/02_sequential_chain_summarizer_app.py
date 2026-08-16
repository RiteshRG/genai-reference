# Implementing RunnableSequence for a two-step summarization pipeline
"""
Sequential pipeline: Topic -> Generate Report -> Summarize Report
Each step takes the output of the previous step as input
"""

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(override=True)

# LLM model for both generation and summarization steps
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# Step 1: Generate detailed report from topic
prompt1 = PromptTemplate(
    template="Generate detailed report on {topic}",
    input_variables=['topic']
)

# Step 2: Create summary from the generated report
prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text \n  {text}",
    input_variables=['text']
)

# Converts model outputs to strings between steps
parser = StrOutputParser()

# RunnableSequence: prompt1 generates report, parser converts to string, prompt2 summarizes it
chain = prompt1 | model | parser | prompt1 | model | parser

result = chain.invoke({'topic':'unemployment in India'})

print(result)

# Visualize the sequential chain structure
chain.get_graph().print_ascii()