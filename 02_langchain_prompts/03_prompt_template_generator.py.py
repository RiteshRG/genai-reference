# ==========================================
# Topic: PromptTemplate
#
# This file demonstrates how to create a reusable prompt template
# with placeholders for dynamic values.
#
# Why use it?
# PromptTemplate separates the instruction text from the data values,
# making prompts cleaner and easier to reuse.
#
# Common use cases:
# - Summarization
# - Translation
# - Custom question answering
# ==========================================

from langchain_core.prompts import PromptTemplate


# Create a PromptTemplate with a text prompt that contains placeholders.
# These placeholders will later be filled with values such as the paper name
# and the chosen explanation style.
template = PromptTemplate(
    template =""""
    Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}
1. Mathematical Details:
    - Include relevant mathematical equations if present in the paper.
    - Explain the mathematical concepts using simple, intuitive code snippets where
applicable.
2. Analogies:
    - Use relatable analogies to simplify complex ideas.
If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
Ensure the summary is clear, accurate, and aligned with the provided style and length.
    """,
    # input_variables tells LangChain which placeholders must be supplied.
    input_variables = ['paper_input','style_input','length_input'],
    # validate_template ensures the placeholders are defined correctly.
    validate_template=True # Validates placeholders against input_variables
)

# Save the prompt template to disk so it can be reused later.
# This is helpful when the same prompt is used by multiple apps or scripts.
template.save('template.json')