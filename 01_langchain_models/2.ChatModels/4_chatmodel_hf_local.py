# This example demonstrates how to wrap a local Hugging Face pipeline in a LangChain chat model.
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os

# Setting the Hugging Face cache directory helps reuse downloaded models locally.
os.environ['HF_HOME'] = 'D:/huggingface_cache'

# The pipeline is created from a model identifier and configured for text generation.
llm  = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100
    )
)

# ChatHuggingFace adapts the pipeline into a chat-style interface for LangChain.
model = ChatHuggingFace(llm=llm)

# The invoke call sends the prompt through the chat wrapper and returns the model output.
result = model.invoke("What is the capital of india")

# The content attribute exposes the textual answer from the chat response.
print(result.content)