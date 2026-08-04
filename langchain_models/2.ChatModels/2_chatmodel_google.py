# This example uses a Google-backed chat model for conversational generation in LangChain.
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# Loading the environment again ensures the provider credentials are available at runtime.
load_dotenv(override=True)

# The model instance represents a chat-capable Gemini integration.
model = ChatGoogleGenerativeAI(model='gemini-3.6-flash')

# A prompt is sent to the model through the invoke method to get a response.
result = model.invoke("What is the capital of india")

# The text attribute provides the generated answer in a simple string form.
print(result.text)

