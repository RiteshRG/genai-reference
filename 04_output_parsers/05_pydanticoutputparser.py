"""
**PydanticOutputParser**

What is PydanticOutputParser?
A structured output parser that uses Pydantic models to VALIDATE and ENFORCE schema when processing LLM responses.

Key Advantages over previous parsers:
- Strict Schema Enforcement: Must have exact fields with correct types
- Type Safety: Converts strings to specified Python types (int, bool, etc.)
- Validation: Checks constraints like age > 18, required fields, string lengths, etc.
- Type Conversion: Automatically converts "25" (string) to 25 (int)
- Fails Fast: Raises error if LLM output doesn't match the schema

How it differs:
- JsonOutputParser: "Give me JSON" → no type checking
- StructuredOutputParser: "Give me these fields" → no type checking
- PydanticOutputParser: "Give me typed fields with constraints" → strict validation

"""

# Task: Generate a fictional person with validation
# Requirements:
#   - name: string
#   - age: integer, must be > 18
#   - city: string
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
from pydantic import BaseModel, Field  # BaseModel: base class for data validation; Field: add constraints/metadata
from typing import Annotated  # Annotated: attach metadata to type hints (e.g., description, constraints)

load_dotenv(override=True)

# Define the model 
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# BaseModel: Pydantic class that automatically validates data when instantiated
# Annotated[type, Field(...)]: Combines type hint with validation metadata
# Field(gt=18): gt = "greater than"; enforces age > 18 (validation constraint)
# Field(description=...): Provides descriptions to help the LLM understand what to return
class Person(BaseModel):
    name: Annotated[str, Field(description='Name of the person')]  # String field
    age: Annotated[int, Field(gt=18, description="Age of the person")]  # Integer field with constraint: age > 18
    city: Annotated[str, Field(description="Name of the city the person belongs to")]  # String field

# Create PydanticOutputParser with the Person model
# The parser will validate that LLM output matches Person schema and convert it to a Person instance
parser = PydanticOutputParser(pydantic_object=Person) 

# PromptTemplate with format instructions from Pydantic schema
# get_format_instructions(): Generates JSON schema that includes types and constraints (e.g., "age: integer > 18")
template = PromptTemplate(
    template="""
Generate the name, age, and city of one fictional {place} person.

Return ONLY the JSON object.
Do not provide Python code.
Do not provide explanations.

{format_instruction}
""",
    input_variables=['place'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

# Chain: prompt (with Pydantic schema) → model → parser
chain = template | model | parser

# invoke() with the place variable
# Result is a Person instance (Python object), not a dict
# If age <= 18 or any field is missing/wrong type, Pydantic will raise a ValidationError
result = chain.invoke({'place':'pakistan'})

# result is a Person object, so we can access: result.name, result.age, result.city
print(result,"\n\n----------\n",type(result))  # Type will be <class '__main__.Person'>
