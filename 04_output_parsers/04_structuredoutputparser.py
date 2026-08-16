"""
StructuredOutputParser

StructuredOutputParser is an output parser in LangChain that enforces a specific output structure
by defining what fields the model should return (ResponseSchema).

Difference from JsonOutputParser:
- JsonOutputParser: Just extracts JSON, no schema enforcement
- StructuredOutputParser: Ensures LLM returns exactly these fields with descriptions

However, it still doesn't validate data types or constraints (that's where Pydantic comes in).
"""

""" 
**Disadvantage**
   - No data validation

Solution?
    - Use (PydanticOutputParser)
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv

load_dotenv(override=True)

# Define the model 
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# ResponseSchema: Defines the expected structure of the LLM output
# Each field has a name and description that guides the LLM
schema = [
    ResponseSchema(name='fact_1', description='fact 1 about the topic'),
    ResponseSchema(name='fact_2', description='fact 2 about the topic'),
    ResponseSchema(name='fact_3', description='fact 3 about the topic'),
    ResponseSchema(name='fact_4', description='fact 4 about the topic'),
]

# from_response_schemas(): Creates a parser from the defined schema
parser = StructuredOutputParser.from_response_schemas(schema)

# PromptTemplate with format instructions from the parser
# get_format_instructions(): Tells the LLM what exact fields and format to return
template = PromptTemplate(
    template="Give 4 facts about the {topic} \n {format_instruction}",
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

# Chain: prompt (with schema instructions) → model → parser
chain = template | model | parser

# invoke() with the topic
# Result is a dictionary with keys: fact_1, fact_2, fact_3, fact_4
result = chain.invoke({'topic': 'black hole'})

print(result)
print(f"\n\n------------\n{type(result)}")  # Should be <class 'dict'>


# Without chain
"""
prompt = template.invoke({'topic':'black hole'})

result = model.invoke(prompt)

final_result = parser.parse(result.content)

print(final_result)

"""

