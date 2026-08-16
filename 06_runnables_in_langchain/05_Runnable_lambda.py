"""
4. RunnableLambda

RunnableLambda is a runnable primitive that allows you to apply custom Python functions
within an AI pipeline. It acts as a bridge between different components.

Use Cases:
- Data transformation and preprocessing
- Custom calculations and analysis
- Filtering and validation
- Post-processing LLM outputs

Flow:
     Input → RunnableLambda(custom_function) → Function Result

Example code:
from langchain_core.runnables import RunnableLambda

def count_length(text):
    return len(text)

chain = RunnableLambda(count_length)
result = chain.invoke("Why did the chicken cross the road?")
print(result)  # Output: 37 (character count)
"""

###### Task: RunnableLambda
# Combine joke generation with custom analysis:
#
# Topic → Prompt → LLM → Joke
#                       ├──→ RunnablePassthrough → Original Joke
#                       └──→ RunnableLambda(count_words) → Word Count
#                                ↓
#                         {'joke': '...', 'word_count': N}

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableSequence, RunnablePassthrough, RunnableLambda

load_dotenv()

prompt1 = PromptTemplate(
    template = "Write a joke about {topic}",
    input_varables = ['topic']
)

parser = StrOutputParser()

model  = ChatGroq(model="llama-3.3-70b-versatile", temperature = 2)


joke_gen = RunnableSequence(prompt1, model, parser)

def word_count(text):
    return len(text.split())

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word count': RunnableLambda(word_count)
})

final_chain = RunnableSequence(joke_gen, parallel_chain)

result = final_chain.invoke({'topic':'AI'})

final_result = """{} \nword count:  {}""".format(result['joke'],result['word count'])

print(final_result)