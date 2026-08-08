# GenRefer – GenAI Learning Journey

**GenRefer** is my personal repository for learning and experimenting with **Generative AI**, **LangChain**, and the concepts used to build modern AI applications.

The goal of this repository is to understand GenAI through hands-on examples, small projects, and well-documented code. As I learn new topics, I organize them into dedicated folders with practical implementations and notes.

## 🚀 What You'll Find

This repository will gradually cover topics such as:

- Large Language Models (LLMs)
- Chat Models
- Prompt Engineering
- Prompt Templates
- Embeddings
- Output Parsers
- Vector Stores
- Retrievers
- Retrieval-Augmented Generation (RAG)
- AI Agents
- LangChain Components
- Other GenAI concepts and experiments

## 📂 Repository Structure

```text
GenRefer/
├── 01_langchain_models/
├── 02_langchain_prompts/
├── 03_langchain_structured_output/
├── ...
```

Each topic is organized into its own folder with examples, explanations, and practical implementations.

### 03_langchain_structured_output

This folder contains the structured-output learning path for LangChain and GenAI applications.

The main goal is to show how an LLM can be guided to return data in a strict shape through `with_structured_output()` instead of producing loose free-form text.

The examples in this folder cover:

- `TypedDict`-based schema definitions for simple structured response shapes.
- `Pydantic` models for validation-friendly object definitions.
- JSON Schema dictionaries for language-independent, contract-style data definitions.
- Practical `ChatGroq` and `LangChain` calls that bind those schemas to a model using `with_structured_output()`.

The files inside this folder include:

- `01_typeddict_demo.py` — a basic `TypedDict` schema example.
- `02_with_structured_output_typeddict.py` — a LangChain `with_structured_output()` example using `TypedDict`.
- `03_pydantic_demo.py` — a standalone Pydantic validation and serialization example.
- `04_with_structured_output_pydantic.py` — a LangChain structured-output example using a Pydantic-style schema contract.
- `05_with_structured_output_json.py` — a JSON Schema-driven structured-output demonstration.
- `langchain_with_structured_output_notes.md` — notes about `with_structured_output()`, JSON mode, and tool-calling patterns.
- `genai_structured_output_schema_notes.md` — deeper notes about schema design using `TypedDict`, `Pydantic`, and JSON Schema.
- `json_shema.json` — a sample JSON Schema artifact for structured output.
- `requirements.txt` — dependencies used by the examples.

This section is part of the repository’s structured-output journey, where the student learns how schema definitions connect to model responses and application-level data contracts.

## 🎯 Purpose

This repository serves as my personal reference guide and learning journal. Every example is designed to help me understand GenAI concepts by building them from scratch, documenting key ideas, and practicing real-world use cases.

As my learning progresses, this repository will continue to grow with new topics, examples, and projects.

---

⭐ If you're also learning GenAI and LangChain, feel free to explore, learn, and build along with this repository.
