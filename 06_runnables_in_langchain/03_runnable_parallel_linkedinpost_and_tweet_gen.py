"""
2. RunnableParallel

RunnableParallel is a runnable primitive that allows multiple runnables to execute in parallel.

Each runnable receives the SAME input and processes it independently, producing a dictionary
of outputs where keys are the chain names and values are the results.

Flow:
                 ┌→ Chain 1 (tweet) → tweet output
Input (topic) ─→ Parallel ┤
                 └→ Chain 2 (linkedin) → linkedin output
                           ↓
                    {'tweet': '...', 'linkedin': '...'}

Use Case: Generate multiple variations or formats from the same input simultaneously.
"""

###### Task: RunnableParallel
# Simultaneously generate a tweet and a LinkedIn post from the same topic

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableSequence

load_dotenv()

# Prompt for generating a tweet (shorter, more casual tone)
prompt1 = PromptTemplate(
    template = "Generate the tweet about {topic}",
    input_varables = ['topic']
)

# Prompt for generating a LinkedIn post (longer, more professional tone)
prompt2 =  PromptTemplate(
    template = "Generate LinkedIn post about - {topic}",
    input_varables = ['topic']
)

# LLM for content generation
model  = ChatGroq(model="llama-3.3-70b-versatile", temperature = 2)

# Parser to extract text from LLM output
parser = StrOutputParser()

# Parallel execution: Both sub-chains run concurrently
# Each receives the same input {'topic': 'AI'} but processes it independently
parallel_chain = RunnableParallel({
    'tweet': RunnableSequence(prompt1, model, parser),      # Sub-chain 1: topic → prompt1 → LLM → parser
    'linkedin': RunnableSequence(prompt2, model, parser)    # Sub-chain 2: topic → prompt2 → LLM → parser
})

# Output structure: Dictionary with 'tweet' and 'linkedin' keys
# Example: {'tweet': 'Great tweet about AI!', 'linkedin': 'Detailed LinkedIn post about AI...'}

# Execute the parallel chain with a topic
result = parallel_chain.invoke({'topic': 'AI'})

# Print results separately for clarity
print(result['tweet'],"\n\n-------------\n")

print(result['linkedin'])