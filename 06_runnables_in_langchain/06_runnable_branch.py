"""
5. RunnableBranch

RunnableBranch is a control flow component in LangChain that allows you to conditionally
route input data to different chains or runnables based on custom logic.

It functions like an if/elif/else block for chains:
- Define condition functions that evaluate the input
- Each condition is associated with a runnable to execute if True
- First matching condition is executed
- If no condition matches, a default runnable is used (optional)

Flow:
                 ┌─ Condition 1 → Chain 1 → Output 1
Input → Branch ──╎─ Condition 2 → Chain 2 → Output 2
                 └─ Else (default) → Default Chain → Default Output

Example code:
from langchain_core.runnables import RunnableBranch

branch = RunnableBranch(
    (lambda x: x > 100, lambda x: "Large number"),
    (lambda x: x > 50, lambda x: "Medium number"),
    lambda x: "Small number"  # Default
)

print(branch.invoke(150))  # Output: "Large number"
print(branch.invoke(75))   # Output: "Medium number"
print(branch.invoke(20))   # Output: "Small number"
"""

###### Task: RunnableBranch
# Topic → Prompt → LLM → Output Parser → RunnableBranch
#
# Condition: Check word count of generated text
# - If word_count > 500 → Summarize the text
# - Else (word_count ≤ 500) → Return as-is (RunnablePassthrough)
#
# RunnableBranch conditionally selects which chain to execute based on the input.

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnableBranch, RunnableSequence, RunnablePassthrough, RunnableLambda

load_dotenv()

# Prompt for generating a detailed report on a topic
prompt1 = PromptTemplate(
    template = "Write a detailed report on Topic: {topic}",
    input_varables = ['topic']
)

# Prompt for summarizing long text
prompt2 = PromptTemplate(
    template = "Summarize the following text: \n {text}",
    input_varables = ['text']
)

parser = StrOutputParser()

model  = ChatGroq(model="llama-3.3-70b-versatile", temperature = 2)

# Stage 1: Generate a detailed report
report_gen_chain = RunnableSequence(prompt1, model, parser)

# Stage 2: Conditionally process the report based on length
# Condition: If word count > 500, summarize; otherwise return as-is
branch_chain = RunnableBranch(
    # If condition is true, execute the first runnable (summarization)
    (lambda x: len(x.split()) > 500, RunnableSequence(prompt2, model, parser)),
    # Else (default), execute this runnable (pass through unchanged)
    RunnablePassthrough()
)

# Combined flow: Generate report → Check length → Summarize if needed or keep as-is
final_chain = RunnableSequence(report_gen_chain, branch_chain)

# Execute the chain
result = final_chain.invoke({'topic':'Russia vs Rkraine'})

# Print result (either summarized or original, depending on length)
print(result)

