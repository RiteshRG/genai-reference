# ==========================================
# Topic: Message Types in LangChain
#
# This file teaches the three core message roles used in chat-based LLM apps:
# SystemMessage, HumanMessage, and AIMessage.
#
# Why use it?
# These message types give the model clear role information,
# which is important for multi-turn conversations.
#
# Common use cases:
# - Chatbots
# - Assistants
# - Conversational agents
# ==========================================

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

# Load environment variables so API keys and other secrets
# can be read from the local environment.
load_dotenv(override=True)

# Create the chat model that will process role-based messages.
model = ChatGroq(model="llama-3.1-8b-instant")

# Build a simple conversation as a list of message objects.
# A SystemMessage sets the assistant's behavior,
# while HumanMessage represents the user's input.
messages = [
    SystemMessage(content='You are a helful assistant'),
    HumanMessage(content='tell me about LangChain')
]

# Send the full message list to the model.
# The LLM can now interpret the conversation more clearly than with plain strings.
result = model.invoke(messages)
# Store the model reply as an AIMessage so the history remains structured.
messages.append(AIMessage(content=result.content))

print(messages)
