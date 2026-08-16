# JSON OUTPUT Parser

# **Key Limitation** of JsonOutputParser:
# - Can generate JSON format from LLM output
# - BUT does NOT enforce strict schema validation
# - The LLM may return wrong data types, missing fields, or extra fields 
#Example
"""
Suppose you want this:

{
    "name": "Ritesh",
    "age": 25,
    "city": "Goa"
}

With JsonOutputParser, the model may return:

{
    "name": "Ritesh",
    "age": "twenty-five",
    "city": "Goa"
}

or:

{
    "name": "Ritesh",
    "city": "Goa"
}

"""

# To enforce schema, we need more powerful parsers like StructuredOutputParser or PydanticOutputParser


from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser # import JsonOutputParser from langchain_core.output_parsers


load_dotenv(override=True)

# Define the model 
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# Create a JsonOutputParser instance
# This parser extracts JSON from model responses but doesn't validate the structure
parser = JsonOutputParser()

# Creating prompt template
# input_variables=[]: No dynamic variables needed (empty dict passed to invoke())
# partial_variables: Variables that stay the same for every invocation
template = PromptTemplate(
    template='Give me the name, age and city of the fictional person \n {format_instruction}',
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions()} 
    # get_format_instructions(): Generates JSON format hints for the LLM
    # partial_variables: Injects these instructions into the template automatically
)


# without chain (manual approach):
"""
prompt = template.format()  # template.format() is for templates with no variables
# model invoke
result = model.invoke(prompt)
# parser.parse() manually extracts JSON from the text response
final_result = parser.parse(result.content)
print(final_result)  # Dictionary/list from parsed JSON
print(type(final_result))  # Type will be dict or list
"""

# with chain (automatic approach): 
# Chain: prompt → model → parser
chain = template | model | parser

# invoke({}) with empty dict because we have no input_variables
# The result is a Python dictionary (parsed JSON), not a string or object
result = chain.invoke({})

print(result)  # Print the parsed JSON as a Python dictionary





