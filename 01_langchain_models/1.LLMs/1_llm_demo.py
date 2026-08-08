# This example shows the simplest way to call an LLM through LangChain.
from langchain_openai import OpenAI
from dotenv import load_dotenv

# Loading environment variables keeps API credentials out of the source code.
load_dotenv()

# A plain LLM is used here for direct text generation without a chat-specific wrapper.
llm = OpenAI(model='gpt-3.5-turbo-instruct')

# The invoke method sends a prompt to the model and returns its generated response.
result = llm.invoke("What is the capital of India")

print(result)
