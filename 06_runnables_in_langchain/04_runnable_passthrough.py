"""
3. RunnablePassthrough

RunnablePassthrough is a special Runnable primitive that simply returns the input as output
without modifying it. It passes data through unchanged.

Use Case: In parallel chains, to preserve an intermediate output while other branches process it.

Flow:
     Input → RunnablePassthrough → Same Input (unchanged)

Example code:
from langchain_core.runnables import RunnablePassthrough
chain = RunnablePassthrough()
result = chain.invoke("Hello")
print(result)  # Output: "Hello"
"""

###### Task: RunnablePassthrough
# Problem: In RunnableSequence, each output becomes the next input, so intermediate values are lost.
#          Example: Joke → Explanation → Only Explanation is returned (Joke is lost)
#
# Solution: Use RunnableParallel + RunnablePassthrough to capture multiple outputs.
#
# Flow:
# Prompt → LLM → Joke
#                  ├──→ RunnablePassthrough → Joke (preserved)
#                  └──→ Explanation Chain → Explanation
#                           ↓
#                      Dictionary: {'joke': '...', 'explanation': '...'}


from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableSequence, RunnablePassthrough

load_dotenv()

# Prompt for generating a joke
prompt1 = PromptTemplate(
    template = "Write a joke about {topic}",
    input_varables = ['topic']
)

# Prompt for explaining the joke (expects the joke as input)
prompt2 =  PromptTemplate(
    template = "short explaination about following joke: \n{text}",
    input_varables = ['text']
)

parser = StrOutputParser()

model  = ChatGroq(model="llama-3.3-70b-versatile", temperature = 2)

# Stage 1: Generate the joke
joke_gen = RunnableSequence(prompt1, model, parser)

# Stage 2: Process the joke through two branches in parallel
# Branch 1: RunnablePassthrough preserves the original joke
# Branch 2: Explanation chain explains the joke
parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),                               # Keep the original joke
    'explaination': RunnableSequence(prompt2, model, parser)    # Generate explanation
})

# Combined flow: Generate joke → Parallel process (preserve & explain)
final_chain = RunnableSequence(joke_gen, parallel_chain)

# Execute and get both joke and explanation
result = final_chain.invoke({'topic':'AI'})

print(result)