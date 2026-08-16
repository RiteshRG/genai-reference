"""
1. RunnableSequence

RunnableSequence is a sequential chain of runnables in LangChain that executes each step
one after another, passing the output of one step as the input to the next.

It is useful when you need to compose multiple runnables together in a structured workflow.

Flow: Prompt → LLM → Parser → Prompt → LLM → Parser

Use Case: When you need to pass the output of one LLM/component directly as input to the next,
ensuring sequential execution and automatic data flow between components.
"""

# Task Demonstration:
# Input (topic) → Prompt (generate joke) → LLM → Parser (extract text)
#               → Prompt (explain joke) → LLM → Parser (extract explanation)

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence

load_dotenv()

# First prompt: Generate a joke based on the input topic
prompt1 = PromptTemplate(
    template = "write a joke about a {topic}",
    input_varables = ['topic']
)

# Second prompt: Explain the generated joke
# This prompt expects 'text' (the joke output) as input from the previous step
prompt2 =  PromptTemplate(
    template = "Short explainaton on following joke - {text}",
    input_varables = ['text']
)

# Parser: Extracts plain text from LLM response
parser = StrOutputParser()

# LLM: The generative model that will create jokes and explanations
model  = ChatGroq(model="llama-3.3-70b-versatile", temperature = 0.7)

# Chain: Sequential execution
# Step 1: Format prompt1 with topic → invoke LLM → parse output
# Step 2: Format prompt2 with the joke → invoke LLM → parse output (final result)
chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)

# Execute the chain
result = chain.invoke({'topic':'AI'})

print(result)