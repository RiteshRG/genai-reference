"""
**Pydantic**

Pydantic is a data validation and data parsing library for Python. It ensures that the data you
work with is correct, structured, and type-safe.
"""

# CONCEPT:
# Pydantic = structure + validation. It defines a Python data model
# with fields and constraints, then validates input into a real object.
from pydantic import BaseModel,EmailStr, Field
from typing import Optional

# NOTE:
# This class describes a Student model with typed fields and a numeric
# guard on cgpa. The runtime parser will coerce/validate incoming data.
class Student(BaseModel):
    name:str ='Amit'
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0,lt=10, default=5, description='......')


# The input data is a plain Python dictionary. Pydantic consumes it as
# a payload meant to satisfy the schema defined by Student.
new_student = {'age':'33', 'email':'abc@gmail.com', 'cgpa':9}

# Pydantic object
# CONCEPT:
# This line creates a runtime-validated Student instance from the input.
# The object has a Python type-safe API instead of being only a raw dict.
students = Student(**new_student)

print("Pydantic object")
print(students)
print("\n\n")

# Dictionary object 
# NOTE:
# The Pydantic model can be converted to a normal Python dictionary,
# which is a useful handoff between application layers.
print("Dictionary object")
stud_dict = dict(students) # convert to dictionry format
print(stud_dict)
print(stud_dict['cgpa'])
print("\n\n")

# JSON object
# CONCEPT:
# model_dump_json() serializes the validated model as JSON text.
# In GenAI applications, JSON is often the practical exchange format
# between an LLM output and downstream business logic.
stud_json = students.model_dump_json()
print("JSON object")
print(stud_json)
print("\n\n")


