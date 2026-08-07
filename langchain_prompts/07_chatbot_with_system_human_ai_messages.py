# ==========================================
# Topic: Chatbot with Message History
#
# This file extends the previous example by keeping a conversation
# history as a list of message objects.
#
# Why use it?
# It shows how a chatbot can remember earlier turns in a structured way.
#
# Common use cases:
# - Customer support bots
# - AI assistants
# - Multi-turn chat applications
# ==========================================

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate, load_prompt
from dotenv import load_dotenv
import streamlit as st

# Load environment variables so API keys and other secrets
# can be read from the local environment.
load_dotenv(override=True)

# Create the chat model that will process the message history.
model = ChatGroq(model="llama-3.1-8b-instant")

# Start the conversation with a system message.
# This gives the assistant a role and behavior instruction.
chat_history = [
    SystemMessage(content='You are a helful assistant'),
]

# Continue the chat until the user types Exit.
while True:
    user_input = input('You: ')
    # Convert each user turn into a HumanMessage.
    chat_history.append(HumanMessage(content=user_input))
    if user_input == 'Exit' or user_input == 'exit':
        break
    # Send the full conversation history so the model can reason over context.
    result = model.invoke(chat_history)
    # Save the assistant reply as an AIMessage for future turns.
    chat_history.append(AIMessage(content=result.content))
    print(f"AI: {result.content}")

# Print the full conversation for review.
print(f"**************\n\n{chat_history}")
