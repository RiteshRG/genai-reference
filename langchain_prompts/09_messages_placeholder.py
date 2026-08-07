# ==========================================
# Topic: MessagesPlaceholder
#
# This file demonstrates how MessagesPlaceholder
# injects previous conversation history into a prompt.
#
# Why use it?
# It allows the LLM to remember previous interactions
# without manually rebuilding the prompt.
#
# Common use cases:
# - Chatbots
# - Customer support
# - AI assistants
# - Multi-turn conversations
# ==========================================

    # Previous conversation is inserted here.
    # Example:
    # Human: "I want to request a refund for my order (Order ID: 12345)."
    # AI: "Your refund request has been submitted and will be processed
    #      within 3–5 business days."
    #
    # Later, the customer asks:
    # Human: "Where is my refund?"
    #
    # Because the previous messages are injected here, the LLM knows
    # that a refund request was already submitted. Without
    # MessagesPlaceholder, the model would only see "Where is my refund?"
    # and wouldn't know what refund the customer is talking about.

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Create a chat template with a system role, a placeholder for prior chat
# history, and a final human question.
# Think of MessagesPlaceholder like a bookmark that is filled with earlier
# conversation turns before the prompt is sent to the model.
chat_template = ChatPromptTemplate([
    ('system', 'You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}') ])

# Load the previous conversation from a text file.
# In this example, the file content is treated as a list of lines,
# which is a simple way to simulate chat history for learning purposes.
chat_history = []
#load chat history
with open('chat_history.txt') as f:
    chat_history.append(f.readlines())

print(chat_history)


# Create the final prompt by binding the chat history and the latest question.
# MessagesPlaceholder expects a list of message-like objects, so this example
# is intentionally simple and educational rather than production-ready.
prompt = chat_template.invoke({
    'chat_history': chat_history[0],
    'query': 'Where is my refund?'
})

print(prompt)

