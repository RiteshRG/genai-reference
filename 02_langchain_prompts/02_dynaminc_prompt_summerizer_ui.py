# ==========================================
# Topic: Dynamic Prompt Templates with load_prompt
#
# This file shows how a prompt can be stored outside the code
# and loaded at runtime using LangChain's prompt loading utilities.
#
# Why use it?
# It makes prompts easier to maintain, test, and reuse.
#
# Common use cases:
# - Multi-step prompt systems
# - Prompt versioning
# - Large prompt libraries
# ==========================================

from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate, load_prompt
from dotenv import load_dotenv
import streamlit as st

# Load environment variables so API keys and other secrets
# can be read from the local environment.
load_dotenv(override=True)

# Create a ChatGroq model object.
# The model will generate the final summary after receiving a filled prompt.
model = ChatGroq(model="llama-3.1-8b-instant")

# Build the Streamlit interface so the user can choose the paper,
# explanation style, and length of the summary.
st.header("Reasearch Tool")

paper_input = st.selectbox("Select Research Paper Name", ["Attention Is All You Need",
"BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox("Select Explanation Style", ["Beginner-Friendly", "Technical",
"Code-Oriented", "Mathematical"] )

length_input = st.selectbox("Select Explanation Length", ["Short (1-2 paragraphs)", "Medium(3-5 paragraphs)", "Long (detailed explanation)"])

# Load a prompt template from a JSON file.
# This is useful because the prompt instructions can be edited
# without changing the Python code.
# Template
template = load_prompt('template.json')

# Fill the placeholders in the prompt using the values chosen by the user.
# The .invoke() method is a convenient way to bind data into a prompt.
prompt = template.invoke({
    'paper_input':paper_input,
    'style_input':style_input,
    'length_input':length_input
})

# When the button is pressed, run the prompt through the model.
# The model sees the fully assembled prompt rather than raw placeholders.
if st.button("Summerize"):
    result = model.invoke(prompt) # static prompt (new prompt every time to get new response fro the llm)
    st.write(result.content)

    # instent of calling .invoke 2 or 3 time we can use chain 