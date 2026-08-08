# Chat models are designed for conversational prompts, unlike plain LLMs used for direct generation.
from langchain_groq import ChatGroq # "Chat" - chatmodel  || OpenAI - "without chat is llm"
from dotenv import load_dotenv

# Overriding existing environment values ensures the latest API credentials are used.
load_dotenv(override=True)

# This configuration initializes a chat-capable model for a lightweight response.
model = ChatGroq(model="llama-3.3-70b-versatile", temperature = 0.3, max_completion_tokens = 1) # chat model i not albe to file open ai llm key

# Invoking the chat model sends a prompt and returns a structured conversational response.
result = model.invoke("what the capital of india")

# The content field exposes the model's text output in a chat-friendly form.
print(result.content)