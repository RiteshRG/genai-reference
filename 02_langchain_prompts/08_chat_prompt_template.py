# ==========================================
# Topic: ChatPromptTemplate
#
# This file demonstrates how to build a chat-style prompt using
# role-based message blocks such as system and human messages.
#
# Why use it?
# ChatPromptTemplate is designed for conversational prompts,
# unlike a plain PromptTemplate which is usually used for single-turn text.
#
# Common use cases:
# - Conversational agents
# - Chatbots
# - Role-based instruction systems
# ==========================================

#from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq 
from dotenv import load_dotenv

# Dynamic template
# This template uses role labels to define the conversation structure.
# The system message gives the assistant a role, and the human message
# provides the actual question.
chat_template = ChatPromptTemplate([
    ('system', 'You are a helpful {domain} expert'),
    ('human','Explain in simple term, what is {topic}')
])

# Invoke the template with the values that should replace the placeholders.
# This is the moment where the template becomes a concrete prompt.
prompt = chat_template.invoke({
    'domain': 'cricket',
    'topic': 'Dusra'
})

print(prompt)





"""
CODE  example 01:

chat_template = ChatPromptTemplate([
    # this dose nt work in 'ChatPromptTemplate'
    # see example 02 above for correct format

    SystemMessage(content="You are a helpful {domain} expert"),
    HumanMessage(content="Explain in simple term, what is {topic}")
])

prompt = chat_template.invoke({
    'domain': 'cricket',
    'topic': 'Dusra'
})

print(prompt)

OUTPUT:
messages=[SystemMessage(content='You are a helpful {domain} expert', additional_kwargs={}, response_metadata={}), HumanMessage(content='Explain in simple term, what is {topic}', additional_kwargs={}, response_metadata={})]

you can see the domain placeholder is not change to cricket

"""