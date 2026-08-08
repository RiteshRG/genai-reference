"""
=========================================
**Pydantic : with_structured_output() **
=========================================
"""

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal, Optional
from pydantic import BaseModel,EmailStr, Field

load_dotenv(override=True)

model = ChatGroq(model="llama-3.3-70b-versatile")

# pydantic shema
class Review(TypedDict):
    Key_themes: Annotated[list[str],Field(description="write down all the key themes discussed in the review in a list") ]

    summary:Annotated[str, Field(description= "A brief summary of the review") ]

    sentiment:Annotated[Literal['positive','Negative'], Field(description='Return the sentiment of the review') ]

    pros: Annotated[Optional[list[str]],Field(description= "write down all the pros inside a list")]

    cons: Annotated[Optional[list[str]], Field(description= "write down all the cons inside a list")]

    name: Annotated[Optional[str], Field(description="Write the name of the reviewer")]

# Specify our dataformat **(with_structured_output(shema))**
structured_output = model.with_structured_output(Review)

response = structured_output.invoke("""I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it's an absolute powerhouse! The Snapdragon 8 Gen 3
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

#converting pydantic object to dictionary object
result = dict(response)      
print(f"__________________\n{result}")
print(f"__________________\n{result['Key_themes']}")
print(f"__________________\n{result['summary']}")
print(f"__________________\n{result['sentiment']}")
print(f"__________________\n{result['pros']}")
print(f"__________________\n{result['cons']}\n")
