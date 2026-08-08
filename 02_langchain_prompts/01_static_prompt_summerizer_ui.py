# ==========================================
# Topic: Static Prompt Invocation
#
# This file demonstrates the simplest form of using a LangChain
# model: send a single user prompt directly to the LLM.
#
# Why use it?
# It helps beginners understand the core idea of prompting:
# provide input, get a response, and display it.
#
# Common use cases:
# - Summarization
# - Text generation
# - Basic Q&A applications
# ==========================================

from langchain_groq import ChatGroq 
from dotenv import load_dotenv
import streamlit as st

# Load environment variables so API keys and other secrets
# can be read from the local environment.
load_dotenv(override=True)

# Create a ChatGroq model object.
# This is the interface that sends requests to the Groq-backed LLM.
model = ChatGroq(model="llama-3.1-8b-instant")

# Build a simple Streamlit UI header.
# This gives the app a clear title for the user.
st.header("Reasearch Tool")

# Collect a single prompt from the user.
# In a real app, this could come from a form, chat box, or API request.
use_input = st.text_input("Enter you prompt")

# When the button is clicked, send the prompt to the model.
# This is a one-shot prompt: the model responds without remembering
# previous conversation context.
if st.button("Summerize"):
    result = model.invoke(use_input) # static prompt (new prompt every time to get new response fro the llm)
    st.write(result.content)