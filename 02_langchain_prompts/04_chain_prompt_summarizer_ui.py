# ==========================================
# Topic: Runnable Chains
#
# This file introduces the idea of chaining a prompt and a model
# so they can be executed as one workflow.
#
# Why use it?
# A chain makes the flow easier to read and avoids manually
# calling prompt and model steps separately.
#
# Common use cases:
# - LLM pipelines
# - Retrieval workflows
# - Multi-step generation systems
# ==========================================

from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate, load_prompt
from dotenv import load_dotenv
import streamlit as st

# Load environment variables so API keys and other secrets
# can be read from the local environment.
load_dotenv(override=True)

# Create the model that will receive the prompt and generate the response.
model = ChatGroq(model="llama-3.1-8b-instant")

# Build the Streamlit interface so the user can choose the paper,
# explanation style, and length of the summary.
st.header("Reasearch Tool")

paper_input = st.selectbox("Select Research Paper Name", ["Attention Is All You Need",
"BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox("Select Explanation Style", ["Beginner-Friendly", "Technical",
"Code-Oriented", "Mathematical"] )

length_input = st.selectbox("Select Explanation Length", ["Short (1-2 paragraphs)", "Medium(3-5 paragraphs)", "Long (detailed explanation)"])

# Load the prompt template from disk.
# This is the same reusable prompt from the previous example.
# Template
template = load_prompt('template.json')

# When the button is clicked, build a chain and execute it.
# The pipe operator | creates a simple runnable chain.
# This is a beginner-friendly way to understand how LangChain workflows connect.
if st.button("Summerize"):
    chain = template | model
    result = chain.invoke({
        'paper_input':paper_input,
        'style_input':style_input,
        'length_input':length_input
    })

    st.write(result.content)

    # instent of calling .invoke 2 or 3 time we can use chain 