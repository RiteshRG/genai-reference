###### Task: LCEL & RunnableSequence
#
# LangChain Expression Language (LCEL) allows us to build chains using the "|" pipe operator.
# This is syntactic sugar for RunnableSequence - both create sequential chains, but LCEL is more readable.
#
# Traditional approach (explicit RunnableSequence):
#     chain = RunnableSequence(prompt, model, parser)
#
# LCEL approach (using pipe operator):
#     chain = prompt | model | parser
#
# Benefits of LCEL:
# - More intuitive: data flows left to right with "|"
# - Less verbose: no need to import/instantiate RunnableSequence
# - Same functionality: both produce identical results
#
# Flow: Input → Prompt → LLM → Parser → Output

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Prompt template: Generates a request for a short joke about a topic
prompt = ChatPromptTemplate.from_template(
    "Tell me a short joke about {topic}"
)

# LLM: Generative model that creates the joke
model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7
)

# Parser: Extracts plain text from LLM's structured response
parser = StrOutputParser()

# LCEL Chain: Pipe operator chains components together
# Data flow: Input dict → Prompt template → LLM → Parser → Plain text output
# The pipe "|" operator automatically handles output-to-input passing
chain = prompt | model | parser

# Execute the chain with a topic
result = chain.invoke({"topic": "programming"})

print(result)