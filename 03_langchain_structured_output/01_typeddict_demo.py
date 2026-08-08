from typing import TypedDict

# CONCEPT:
# TypedDict is a lightweight Python schema for a structured object.
# It defines expected keys and value types, which is useful when a
# GenAI application wants a predictable JSON-like payload shape.
# This file is the simplest example of a schema for a data record.
class Person(TypedDict):
    name:str
    age:int

# A TypedDict instance is still a regular Python dictionary.
# It is a simple way to describe expected structure without full
# runtime validation support like Pydantic offers.
new_person: Person  = {'name':'Amit', 'age' :'22'}
print(new_person)