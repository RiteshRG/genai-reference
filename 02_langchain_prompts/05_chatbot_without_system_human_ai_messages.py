# ==========================================
# Topic: Simple Chatbot without Structured Messages
#
# This file demonstrates a very basic chatbot loop that sends
# a list of strings to the model.
#
# Why use it?
# It helps explain the difference between a simple list of texts
# and a proper conversation built from message objects.
#
# Common use cases:
# - Learning examples
# - Quick prototypes
# - Minimal chat scripts
# ==========================================

from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate, load_prompt
from dotenv import load_dotenv
import streamlit as st

# Load environment variables so API keys and other secrets
# can be read from the local environment.
load_dotenv(override=True)

# Create the model that will reply to each user message.
model = ChatGroq(model="llama-3.1-8b-instant")

# Store the conversation in a simple Python list.
# This is a beginner-friendly example, but it does not use
# message roles such as SystemMessage or HumanMessage.
chat_history = []

# Run an interactive loop until the user types Exit.
while True:
    user_input = input('You: ')
    # Keep the raw text entered by the user in the history.
    chat_history.append(user_input)
    if user_input == 'Exit' or user_input == 'exit':
        break
    # Send the full history to the model.
    # In real chat apps, this approach is less structured than using message objects.
    result = model.invoke(chat_history)
    # Append the model reply so the conversation grows.
    chat_history.append(result.content)
    print(f"AI: {result.content}")

# Print the final conversation history for inspection.
print(f"**************\n\n{chat_history}")