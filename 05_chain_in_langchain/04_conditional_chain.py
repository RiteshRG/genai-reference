# Implementing RunnableBranch for conditional chain based on sentiment classification
"""
Conditional flow:
1. Classify sentiment (positive/negative)
2. Branch to appropriate response chain based on sentiment
3. Generate appropriate response
"""

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser 
# RunnableBranch: conditionally routes to different chains based on conditions
# RunnableLambda: wraps Python functions as Runnables for custom logic
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
# PydanticOutputParser: ensures structured, typed output (vs unstructured StrOutputParser)
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal, Annotated

load_dotenv(override=True)

# LLM for both classification and response generation
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# Pydantic model defines strict output format for sentiment classification
class Feedback(BaseModel):
    sentiment: Annotated[Literal['positive','negative'], Field(description="Give the sentiment of the feedback")]

# Standard string parser for response generation
str_parser = StrOutputParser()

# Structured parser: returns Feedback object with validated sentiment value
pydantic_parser = PydanticOutputParser(pydantic_object=Feedback)

# Prompt for sentiment classification (with PydanticOutputParser format instructions)
prompt1 = PromptTemplate(
    template="Classify the sentiment of following feedback text into positive or negative \n {feedback} \n {format_instruction}",
    input_variables=['feedback'],
    partial_variables={'format_instruction':pydantic_parser.get_format_instructions()}
)

# Prompt for responding to positive feedback
prompt2 = PromptTemplate(
    template="""
Write a short and polite response to the customer's positive feedback.

Customer feedback:
{feedback}
""",
    input_variables=['feedback'],
)

# Prompt for responding to negative feedback
prompt3 = PromptTemplate(
    template="""
Write a short and polite response to the customer's negative feedback.

Customer feedback:
{feedback}
""",
    input_variables=['feedback'],
)

# Part 1: Sentiment classification chain
# Returns Feedback object with sentiment property
classifier_chain = prompt1 | model | pydantic_parser

# Part 2: RunnableBranch routes to different response chains based on sentiment
# Structure: RunnableBranch((condition, chain), ..., default_chain)
brach_chain = RunnableBranch(
    # Positive feedback: use prompt2
    (lambda x: x.sentiment == 'positive', prompt2 | model | str_parser),
    # Negative feedback: use prompt3
    (lambda x: x.sentiment == 'negative', prompt3 | model | str_parser),
    # Default fallback using RunnableLambda
    RunnableLambda(lambda x: "could not find sentiment")
)

# Complete conditional chain: first classify sentiment, then branch to appropriate response
final_chain  = classifier_chain | brach_chain

result = final_chain.invoke({'feedback':'This is a beautiful smartphone'})

print(result)

# Visualize the chain structure
classifier_chain.get_graph().print_ascii()
