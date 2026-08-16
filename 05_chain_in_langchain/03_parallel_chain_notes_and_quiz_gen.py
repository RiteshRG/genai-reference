# Using **Parallel chain** in Lang chain
# we are have built **Notes and Quiz Generator**
"""
Parallel Pipeline for **Notes and Quiz Generator**

                         ┌─────────┐
                         │   Doc   │
                         └────┬────┘
                              │
                    ┌─────────┴─────────┐
                    │                   │
                    ▼                   ▼
             ┌────────────┐      ┌────────────┐
             │  Model 1   │      │  Model 2   │
             └─────┬──────┘      └─────┬──────┘
                   │                   │
                   ▼                   ▼
             ┌────────────┐      ┌────────────┐
             │   Notes    │      │    Quiz    │
             └─────┬──────┘      └─────┬──────┘
                   │                   │
                   └─────────┬─────────┘
                             │
                             ▼
                      ┌──────────────┐
                      │   Model 3    │
                      │    Merge     │
                      │ Notes + Quiz │
                      └──────┬───────┘
                             │
                             ▼
                       ┌───────────┐
                       │  Display  │
                       └───────────┘

"""

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
# RunnableParallel: executes multiple Runnables concurrently and returns results as a dict
from langchain_core.runnables import RunnableParallel

load_dotenv(override=True)

# Model for generating notes
model1 = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# Model for generating quiz
model2 = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7
)

# Prompt for generating study notes
prompt1 = PromptTemplate(
    template="Generate short and simple notes from following \n {text}",
    input_variables=['text']
)

# Prompt for generating quiz questions
prompt2 = PromptTemplate(
    template="Generate 5 short question answer from the following \n {text}",
    input_variables=['text']
)

# Prompt for merging parallel outputs
prompt3 = PromptTemplate(
    template="Merge the provided notes and quiz into singlr document \n Notes -> {notes} \n\n Quiz -> {quiz}",
    input_variables=['notes','quiz']
)

parser = StrOutputParser()

# Part 1: RunnableParallel executes both chains concurrently
# Returns a dict with keys: {"notes": ..., "quiz": ...}
parallel_chain = RunnableParallel({
    "notes":prompt1 | model1 | parser,
    "quiz": prompt2 | model2 | parser
})

# Part 2: Merge the parallel outputs into a single document
merge_chain = prompt3 | model1 | parser

# Final RunnableSequence: Run parallel chains first, then merge their outputs
chain = parallel_chain | merge_chain

text = ""
with open('03_document.txt', 'r', encoding="utf-8") as file:
    text = file.read()

result = chain.invoke({'text':text})

print(result)

chain.get_graph().print_ascii()