"""
=========================================
**Pydantic : with_structured_output() **
=========================================
"""

# CONCEPT:
# This example uses a JSON Schema dictionary as the schema contract for
# structured output. JSON Schema is language-independent and describes a
# JSON object shape for both humans and tools.
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal, Optional
from pydantic import BaseModel,EmailStr, Field

# IMPORTANT:
# load_dotenv() loads environment configuration before the LLM is created.
load_dotenv(override=True)

# The LLM is still a ChatGroq model invoked through LangChain.
# The difference here is that the returned schema is passed as a JSON
# Schema dictionary rather than a Python TypedDict class.
model = ChatGroq(model="llama-3.3-70b-versatile")

# JSON Schema
# NOTE:
# JSON Schema is a standard representation of a data contract.
# It says this object is of type object, has properties, required keys,
# and field-level descriptions and validations. JSON Schema is useful
# when multiple systems need to understand one structure.
json_schema = {
  "title": "Review",
  "type": "object",
  "properties": {
    "key_themes": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "Write down all the key themes discussed in the review in a list"
    },
    "summary": {
      "type": "string",
      "description": "A brief summary of the review"
    },
    "sentiment": {
      "type": "string",
      "enum": ["pos", "neg"],
      "description": "Return sentiment of the review either negative, positive or neutral"
    },
    "pros": {
      "type": ["array", "null"],
      "items": {
        "type": "string"
      },
      "description": "Write down all the pros inside a list"
    },
    "cons": {
      "type": ["array", "null"],
      "items": {
        "type": "string"
      },
      "description": "Write down all the cons inside a list"
    },
    "name": {
      "type": ["string", "null"],
      "description": "Write the name of the reviewer"
    }
  },
  "required": ["key_themes", "summary", "sentiment"]
}


# CONCEPT:
# with_structured_output(json_schema) causes the LLM output to be shaped
# according to a JSON Schema rather than being returned as a loose string.
# JSON Schema = rules describing the data; the actual data payload is the
# JSON object that arrives after the invocation.
structured_output = model.with_structured_output(json_schema)

# This is the same natural-language consumer review input as in the other
# examples. The output contract is a JSON-shaped structure that the caller
# receives in the result variable.
result = structured_output.invoke("""I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it's an absolute powerhouse! The Snapdragon 8 Gen 3
processor makes everything lightning fast-whether I'm gaming, multitasking, or editing photos. The 5000mAh battery easily
lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me
away is the 200MP camera-the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x
actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung's One UI still comes with
bloatware-why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard
pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful

Cons:
Bulky and heavy-not great for one-handed use
Bloatware still exists in One UI
Expensive compared to competitors I""")

# CONCEPT:
# The result is data that follows the schema rules. In memory it is a
# structured response object that can be printed or serialized, while JSON
# Schema remains the contract definition.
#converting pydantic object to dictionary object
#result = dict(response)      
print(f"__________________\n{result}")
"""
print(f"__________________\n{result['Key_themes']}")
print(f"__________________\n{result['summary']}")
print(f"__________________\n{result['sentiment']}")
print(f"__________________\n{result['pros']}")
print(f"__________________\n{result['cons']}\n")"""
