"""
**TypedDict : with_structured_output() **
_____________
Why use TypedDict?

. It tells Python what keys are required and what types of values they should have.
. It does not validate data at runtime (it just helps with type hints for better coding).

-> simple TypedDict
-> Annotated TypedDict
-> Literal
-> More complex -> with pros and cons


Why use TypedDict?
. It tells Python what keys are required and what types of values they should have.
. It does not validate data at runtime (it just hetps with type hints for better coding)

-> simple TypedDict
-> Annotated TypedDict
-> Literal
->More complex ->with pros and cons

"""


from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal, Optional

# IMPORTANT:
# load_dotenv() pulls API credentials and environment configuration
# into the Python runtime so the model can be initialized safely.
load_dotenv(override=True)

# The model is a ChatGroq LLM endpoint. model.invoke() would give a raw
# free-form text answer, while model.with_structured_output(X) asks the
# LLM to follow a schema X when generating the response.
model = ChatGroq(model="llama-3.3-70b-versatile")


# --------------------------
# Simple TypedDict
# --------------------------
def simple_typeddict():
    # Schema
    # NOTE:
    # Review is a TypedDict schema. It expresses the shape that the
    # structured response should follow: a summary and a sentiment.
    class Review(TypedDict):
        summary:str
        sentiment:str

    # CONCEPT:
    # with_structured_output(Review) tells LangChain to bind the model
    # to a schema-aware parser. The returned object is a structured
    # response wrapper that can be invoked like a normal chat model.
    # The ultimate output is dictionary-like and follows the schema.
    structured_output = model.with_structured_output(Review)

    # The prompt is still natural-language input. The difference is the
    # model returns the response in the Review shape instead of free-form text.
    result = structured_output.invoke("""The hardware is great, but the software feels bloated. There are
    too many pre-installed apps that I can't remove. Also, the UI looks outdated compared to
    other brands. Hoping for a software update to fix this. """)
    print("*********Simple TypedDict*********")
    print(f"__________________\n{result}")
    print(f"__________________\n{result['summary']}")
    print(f"__________________\n{result['sentiment']}\n")
    print("=================================\n")


# --------------------------
# Annotated TypedDict
# --------------------------
def annotated_typeddict():
    # Schema
    # NOTE:
    # This Review TypedDict adds field descriptions through Annotated and
    # uses Literal to constrain possible sentiment values.
    # For GenAI structured output, schemas are the contract between the
    # LLM and the application code.
        class Review(TypedDict):
            Key_themes: Annotated[list[str], "write down all the key themes discussed in the review in a list"]
            summary:Annotated[str, "A brief summary of the review"]
            sentiment:Annotated[Literal['positive','Negative'], 'Return the sentiment of the review']
            pros: Annotated[Optional[list[str]], "write down all the pros inside a list"]
            cons: Annotated[Optional[list[str]], "write down all the cons inside a list"]
    
        # CONCEPT:
        # model.with_structured_output(Review) wraps the ChatGroq model
        # with a parser that produces a Python mapping for the declared
        # fields. This is the structured-output pattern used in LangChain.
        structured_output = model.with_structured_output(Review)
    
        # The LLM sees a review text and should return a JSON-like object
        # with the keys summary, sentiment, pros, and cons.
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
        
        print("*********Simple TypedDict*********")
        print(f"__________________\n{result}")
        print(f"__________________\n{result['Key_themes']}")
        print(f"__________________\n{result['summary']}")
        print(f"__________________\n{result['sentiment']}")
        print(f"__________________\n{result['pros']}")
        print(f"__________________\n{result['cons']}\n")
        print("=================================\n")



# CONCEPT:
# if __name__ == "__main__": ensures this function is executed only when
# the file is run directly, not when it is imported by another module.
if __name__ == "__main__":
    annotated_typeddict()