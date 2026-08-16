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
├── 04_output_parsers/
├── 05_chain_in_langchain/
├── 06_runnables_in_langchain/
├── 07_document_loaders_in_langchain/
├── 08_text_splitters_in_langchain/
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

### 04_output_parsers

This folder focuses on converting raw LLM outputs into usable application data through LangChain output parsers.

The examples in this section cover:

- Plain string parsing with `StrOutputParser` for simple text generation flows.
- JSON parsing for extracting structured data from model responses.
- Structured and schema-based parsing for consistent application contracts.
- Pydantic-based parsing for validation-friendly object creation.

The files in this folder include:

- `01_without_stroutputparser.py` — a baseline example without parser-based output handling.
- `02_stroutputparser.py` — parsing model output as plain text.
- `03_jsonoutputparser.py` — converting model output into JSON-like structures.
- `04_structuredoutputparser.py` — parsing model responses using a structured contract.
- `05_pydanticoutputparser.py` — validating and converting output into Pydantic models.
- `requirements.txt` — dependencies used for these parser workflows.

This section is part of the repository’s practical understanding of how model output can be transformed into clean, structured, and reliable data.

### 05_chain_in_langchain

This folder demonstrates how to combine LangChain components into working execution flows using chaining patterns.

The examples in this folder cover:

- Simple chains for basic prompt-to-model processing.
- Sequential chains for multi-step workflows and chained reasoning.
- Parallel chains for generating multiple outputs from the same input.
- Conditional logic for routing output based on runtime conditions.

The files inside this folder include:

- `01_simple_chain.py` — a simple sequential LangChain workflow.
- `02_sequential_chain_summarizer_app.py` — a multi-step summarization chain example.
- `03_parallel_chain_notes_and_quiz_gen.py` — parallel content generation from one input.
- `04_conditional_chain.py` — conditional routing in a chain.
- `03_document.txt` — sample input used in chain examples.
- `requirements.txt` — dependencies for the chain examples.

This section introduces the building blocks behind more advanced LangChain orchestration and multi-step AI pipelines.

### 06_runnables_in_langchain

This folder is a focused learning reference for LangChain’s `Runnable` interface and LangChain Expression Language (LCEL).

The main goal is to explain how AI workflows can be built as composable components using:

- `RunnableSequence` for step-by-step execution.
- `RunnableParallel` for simultaneous output generation.
- `RunnablePassthrough` for preserving intermediate values.
- `RunnableLambda` for custom function-based transformations.
- `RunnableBranch` for conditional execution paths.
- LCEL pipe syntax for readable chain composition.

The folder includes examples such as joke generation, explanation flows, parallel content generation, and conditional routing, all designed to help understand how runnable-based pipelines work in practice.

### 07_document_loaders_in_langchain

This folder covers how LangChain loads raw data from different sources and converts it into `Document` objects usable in LLM and RAG workflows.

The examples in this folder cover:

- `TextLoader` for reading plain text files.
- `PyPDFLoader` for extracting PDF content page by page.
- `DirectoryLoader` for loading many files from a folder.
- `load()` versus `lazy_load()` for eager versus streaming document loading.
- `WebBaseLoader` for retrieving content from URLs.
- `CSVLoader` for turning rows into document objects.

This section helps connect data ingestion to vector stores, chunking, retrieval, and other downstream GenAI workflows.

### 08_text_splitters_in_langchain

This folder is a learning module for splitting large text into smaller, more useful chunks for LLM and RAG pipelines.

The examples in this folder cover:

- `CharacterTextSplitter` for simple fixed-size chunking.
- `RecursiveCharacterTextSplitter` for structure-aware splitting.
- Language-specific splitting for code and formatted documents.
- `SemanticChunker` for meaning-based chunking using embeddings.

The learning material in this section emphasizes why chunking matters for context windows, retrieval quality, and efficient GenAI applications.

## 🎯 Purpose

This repository serves as my personal reference guide and learning journal. Every example is designed to help me understand GenAI concepts by building them from scratch, documenting key ideas, and practicing real-world use cases.

As my learning progresses, this repository will continue to grow with new topics, examples, and projects.

---

⭐ If you're also learning GenAI and LangChain, feel free to explore, learn, and build along with this repository.
