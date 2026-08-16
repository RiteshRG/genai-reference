# Runnables in LangChain

A comprehensive learning reference project demonstrating LangChain's Runnable architecture and LangChain Expression Language (LCEL).

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [What are Runnables?](#2-what-are-runnables)
3. [LangChain Expression Language (LCEL)](#3-langchain-expression-language-lcel)
4. [Runnable Concepts Covered](#4-runnable-concepts-covered)
5. [File-by-File Guide](#5-file-by-file-guide)
6. [Runnable Flow Diagrams](#6-runnable-flow-diagrams)
7. [Runnable Comparison](#7-runnable-comparison)
8. [Key Takeaways](#8-key-takeaways)
9. [Future Reference](#9-future-reference)

---

## 1. Project Overview

This project is a personal learning reference designed to demonstrate and explain LangChain's **Runnable** architecture. 

**Purpose:** Understand how to build modular, composable AI chains using:
- Individual Runnable components
- Sequential and parallel execution patterns
- Conditional routing
- Custom functions and transformations
- Modern LCEL (LangChain Expression Language) syntax

**Target Audience:** Developers learning LangChain who want to understand how to structure complex AI workflows using Runnables.

---

## 2. What are Runnables?

### Definition

In LangChain, a **Runnable** is a standardized interface for components that process input and produce output. Think of it as a common "contract" that all components follow.

### The Problem Runnables Solve

Before Runnables, different LangChain components had different methods:

```
PromptTemplate  → format()       ❌ Different methods
LLM             → predict()      ❌ Hard to compose
OutputParser    → parse()        ❌ Low flexibility
```

### The Solution

Runnables standardize everything with a common interface:

```
PromptTemplate  → invoke()       ✓ Same method
LLM             → invoke()       ✓ Easy to compose
OutputParser    → invoke()       ✓ High flexibility
```

### Core Concept

**Every Runnable has an `invoke()` method** that:
- Takes an input
- Processes it
- Returns an output
- Can be chained with other Runnables

### Key Benefits

- **Composability:** Chain components together easily
- **Flexibility:** Mix and match different types of Runnables
- **Clarity:** Clear data flow through components
- **Reusability:** Compose complex workflows from simple building blocks

---

## 3. LangChain Expression Language (LCEL)

### What is LCEL?

LangChain Expression Language (LCEL) is a modern syntax for building chains using the **pipe operator** `|`.

### Why Use LCEL?

#### Traditional Approach (RunnableSequence)
```python
from langchain_core.runnables import RunnableSequence

chain = RunnableSequence(prompt, model, parser)
```

#### LCEL Approach (Pipe Operator)
```python
chain = prompt | model | parser
```

### Advantages of LCEL

1. **Readability:** Data flows left-to-right, just like a pipeline
2. **Simplicity:** No need to import or instantiate `RunnableSequence`
3. **Intuitiveness:** `|` visually represents data flow
4. **Same Power:** Both approaches produce identical results

### LCEL Example

```python
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")
model = ChatGroq(model="llama-3.3-70b-versatile")
parser = StrOutputParser()

# LCEL chain
chain = prompt | model | parser

result = chain.invoke({"topic": "programming"})
```

### How It Works

- Each component in the chain is a Runnable
- The `|` operator passes the output of the left Runnable as input to the right Runnable
- The chain executes sequentially from left to right
- The final result is returned from the last Runnable

---

## 4. Runnable Concepts Covered

### 4.1 RunnableSequence

**What It Is:** A sequential chain of Runnables that executes each step one after another, passing output as input to the next step.

**Problem It Solves:** When you need to execute a series of transformations in order, ensuring the output of one becomes the input of the next.

**How It Works:**
```
Input → Runnable 1 → Output 1 → Runnable 2 → Output 2 → Runnable N → Final Output
```

**Flow Visualization:**
```
Topic → Prompt Template → LLM → Parser → Output
(generate joke)      (extract text)

Topic → Prompt 1 → LLM → Parser → Prompt 2 → LLM → Parser → Final Output
(generate joke)  (extract text)  (explain joke)
```

**Use Case:** When building step-by-step workflows like:
- Generate content → Parse output → Use for next task
- Prompt → Generate → Extract → Transform

**File:** [`02_runnable_sequence_joke_gen_and_explaination.py`](02_runnable_sequence_joke_gen_and_explaination.py)

**Example:**
```python
# Traditional RunnableSequence
chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)
result = chain.invoke({'topic': 'AI'})

# Same with LCEL
chain = prompt1 | model | parser | prompt2 | model | parser
result = chain.invoke({'topic': 'AI'})
```

---

### 4.2 RunnableParallel

**What It Is:** A Runnable that executes multiple Runnables simultaneously, each receiving the same input and processing it independently.

**Problem It Solves:** When you need to generate multiple outputs from the same input (e.g., create both a tweet and a LinkedIn post from the same topic).

**How It Works:**
```
                     ┌→ Chain 1 → Output 1
Input → Parallel Chain ┤
                     └→ Chain 2 → Output 2

Result: {'chain_1_name': Output 1, 'chain_2_name': Output 2}
```

**Flow Visualization:**
```
                ┌→ Prompt 1 → LLM → Parser → Tweet
Topic → Parallel ┤
                └→ Prompt 2 → LLM → Parser → LinkedIn Post

Output: {'tweet': '...', 'linkedin': '...'}
```

**Use Case:** When you need:
- Multiple variations of content from one input
- Parallel processing to improve performance
- Different outputs from the same source

**File:** [`03_runnable_parallel_linkedinpost_and_tweet_gen.py`](03_runnable_parallel_linkedinpost_and_tweet_gen.py)

**Example:**
```python
from langchain_core.runnables import RunnableParallel

parallel_chain = RunnableParallel({
    'tweet': prompt1 | model | parser,
    'linkedin': prompt2 | model | parser
})

result = parallel_chain.invoke({'topic': 'AI'})
# Result: {'tweet': '...', 'linkedin': '...'}
```

---

### 4.3 RunnablePassthrough

**What It Is:** A special Runnable that returns its input unchanged, passing it through without modification.

**Problem It Solves:** When using parallel chains, you might want to preserve an intermediate output while other branches process it. Without Passthrough, the intermediate value is lost.

**How It Works:**
```
Input → RunnablePassthrough → Same Input (unchanged)
```

**Flow Visualization:**
```
Problem without Passthrough:
Prompt → LLM → Joke → Explanation → Only Explanation Returned ❌

Solution with Passthrough:
        ┌→ RunnablePassthrough → Joke (preserved)
Joke → Parallel
        └→ Explanation Chain → Explanation

Output: {'joke': '...', 'explanation': '...'}  ✓
```

**Use Case:** In parallel chains when you need:
- Multiple outputs that include an intermediate step
- To preserve original data while transforming copies
- To capture both input and output of a transformation

**File:** [`04_runnable_passthrough.py`](04_runnable_passthrough.py)

**Example:**
```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# Generate joke, then preserve it AND create explanation in parallel
joke_gen = prompt1 | model | parser

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),               # Preserve the joke
    'explanation': prompt2 | model | parser      # Generate explanation
})

final_chain = joke_gen | parallel_chain
result = final_chain.invoke({'topic': 'AI'})
# Result: {'joke': '...', 'explanation': '...'}
```

---

### 4.4 RunnableLambda

**What It Is:** A Runnable that wraps a custom Python function, allowing you to apply arbitrary logic within a chain.

**Problem It Solves:** When you need to perform custom transformations, calculations, or data processing that LLMs can't do (e.g., counting, filtering, API calls, data parsing).

**How It Works:**
```
Input → Custom Python Function → Output (result of function)
```

**Flow Visualization:**
```
Joke → RunnableLambda(word_count) → Word Count Number

Example:
Topic → Prompt → LLM → Joke
                       ├→ RunnablePassthrough → Joke (preserved)
                       └→ RunnableLambda(word_count) → Word Count

Output: {'joke': '...', 'word_count': 47}
```

**Use Case:** For:
- Counting words/characters
- Filtering data based on conditions
- Calling external APIs
- Data validation and transformation
- Post-processing LLM outputs

**File:** [`05_Runnable_lambda.py`](05_Runnable_lambda.py)

**Example:**
```python
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

def word_count(text):
    return len(text.split())

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(word_count)
})

final_chain = (prompt | model | parser) | parallel_chain
result = final_chain.invoke({'topic': 'AI'})
# Result: {'joke': '...', 'word_count': 42}
```

---

### 4.5 RunnableBranch

**What It Is:** A control flow Runnable that conditionally routes input to different chains based on conditions.

**Problem It Solves:** When you need different processing logic based on input properties (like an if/elif/else statement for chains).

**How It Works:**
```
                  ┌→ Condition 1 is True → Execute Chain 1
Input → Branch Chain ┼→ Condition 2 is True → Execute Chain 2
                  └→ No condition matches → Execute Default Chain

The FIRST matching condition is executed.
```

**Flow Visualization:**
```
Topic → Prompt → LLM → Output
                       └→ Branch (check word count)
                          ├→ If word_count > 500 → Summarize
                          └→ Else → Keep As-Is (Passthrough)
                                    ↓
                               Final Output (summarized or original)
```

**Use Case:** For:
- Different processing based on content length
- Routing to different models based on input type
- Conditional logic in AI workflows
- Error handling and fallbacks

**File:** [`06_runnable_branch.py`](06_runnable_branch.py)

**Example:**
```python
from langchain_core.runnables import RunnableBranch, RunnablePassthrough

branch_chain = RunnableBranch(
    # Condition 1: If word count > 500, summarize
    (lambda x: len(x.split()) > 500, summarize_chain),
    # Default: Return as-is
    RunnablePassthrough()
)

final_chain = generate_report | branch_chain
result = final_chain.invoke({'topic': 'AI'})
# Result: Either summarized or original text
```

---

### 4.6 LCEL / Pipe Operator

**What It Is:** Modern syntax for building chains using the pipe operator `|` instead of explicitly creating RunnableSequence objects.

**How It Works:**
```
component1 | component2 | component3
```

Each `|` connects components, passing output as input to the next.

**Flow Visualization:**
```
Input → [component1] → [component2] → [component3] → Output
         prompt         LLM            parser
```

**Benefits:**
- **Readable:** Visual representation of data flow
- **Concise:** Less code, no RunnableSequence boilerplate
- **Flexible:** Mix with other Runnables (Parallel, Branch, Lambda)

**File:** [`07_LCEL.py`](07_LCEL.py)

**Example:**
```python
# LCEL chain
chain = prompt | model | parser | output_filter

# Can be combined with other Runnables
chain = (
    prompt 
    | model 
    | parser 
    | RunnableParallel({'result': RunnablePassthrough(), 'length': RunnableLambda(len)})
)
```

---

## 5. File-by-File Guide

| File | Concept | Demonstrates |
|------|---------|--------------|
| `02_runnable_sequence_joke_gen_and_explaination.py` | RunnableSequence | Sequential execution: Generate joke → Explain joke |
| `03_runnable_parallel_linkedinpost_and_tweet_gen.py` | RunnableParallel | Parallel execution: Generate tweet AND LinkedIn post from same topic |
| `04_runnable_passthrough.py` | RunnablePassthrough | Preserving intermediate outputs in parallel chains |
| `05_Runnable_lambda.py` | RunnableLambda | Custom Python functions in chains (word counting) |
| `06_runnable_branch.py` | RunnableBranch | Conditional routing: Summarize if > 500 words, else keep as-is |
| `07_LCEL.py` | LCEL / Pipe Operator | Modern syntax for building chains with \| |
| `01_runnable_from_scratch/01_langchain_runnable_from_scratch.ipynb` | Basics | Building a simple chain from scratch without frameworks |
| `01_runnable_from_scratch/02_standardizing_components_for_flexible_chains_from_scratch.ipynb` | Runnable Interface | Creating a common `Runnable` interface for all components |

---

## 6. Runnable Flow Diagrams

### RunnableSequence
```
Input
  ↓
[Prompt Template]
  ↓
[LLM]
  ↓
[Parser]
  ↓
Output
```

### RunnableParallel
```
              ┌→ [Chain 1] → Output 1
Input → Parallel ┤
              └→ [Chain 2] → Output 2
                   ↓
            {'key1': Output 1, 'key2': Output 2}
```

### RunnablePassthrough (in Parallel)
```
           ┌→ [Passthrough] → Original Data
Input → ──┤
           └→ [Processing Chain] → Processed Data
                ↓
        {'original': Data, 'processed': Data}
```

### RunnableLambda (in Parallel)
```
            ┌→ [Passthrough] → Original Data
Input → ───┤
            └→ [Lambda(custom_function)] → Custom Output
                 ↓
         {'data': Original, 'analysis': Custom Output}
```

### RunnableBranch
```
                  ┌→ [Chain for True] → Output A
Input → [Condition] ─ If True
                  └→ [Chain for False] → Output B
                     (Default)
```

### LCEL / Pipe Operator
```
Input → [A] | [B] | [C] → Output
          ↓     ↓     ↓
        Output of A becomes input of B
        Output of B becomes input of C
```

---

## 7. Runnable Comparison

| Runnable | Purpose | When to Use | Input | Output |
|----------|---------|-----------|-------|--------|
| **Sequence** | Sequential execution | Chain multiple steps where each output feeds to next step | Single | Single |
| **Parallel** | Concurrent execution | Generate multiple outputs from same input simultaneously | Single | Dictionary (multiple outputs) |
| **Passthrough** | Preserve data | Keep intermediate output while processing copies in parallel | Any | Same as input |
| **Lambda** | Custom logic | Apply custom Python functions (counting, filtering, API calls) | Any | Result of function |
| **Branch** | Conditional routing | Route to different chains based on input conditions | Any | Output from selected chain |
| **LCEL/Pipe** | Syntax sugar | Build sequences with readable `\|` operator instead of explicit RunnableSequence | Single | Single |

### Decision Tree

```
Do you need multiple outputs from one input?
├─ Yes → Use RunnableParallel
└─ No → Continue

Do you need conditional routing?
├─ Yes → Use RunnableBranch
└─ No → Continue

Do you need custom Python logic?
├─ Yes → Use RunnableLambda
└─ No → Continue

Do you need to preserve intermediate outputs?
├─ Yes → Use RunnablePassthrough (in Parallel)
└─ No → Use RunnableSequence or LCEL

Use LCEL (pipe operator) for cleaner syntax!
```

---

## 8. Key Takeaways

### Core Principles

1. **Standardized Interface:** All Runnables use `invoke()` method
2. **Composability:** Chain any Runnable with any other using `|`
3. **Data Flow:** Input flows left-to-right through the chain
4. **Parallel Execution:** Parallel branches run independently
5. **Conditional Logic:** Branch routes based on conditions
6. **Custom Functions:** Lambda wraps Python functions

### Best Practices

1. **Use LCEL Syntax:** `chain = prompt | model | parser` is cleaner than RunnableSequence
2. **Preserve Intermediate Outputs:** Use Passthrough in Parallel when you need multiple results
3. **Organize Complex Chains:** Break large chains into smaller sub-chains for readability
4. **Use Lambda for Custom Logic:** Don't try to force everything through LLMs
5. **Leverage Parallelism:** Use Parallel when multiple independent operations are needed
6. **Plan Branching Logic:** Define clear conditions before using Branch

### Common Patterns

#### Pattern 1: Generate and Analyze
```python
chain = (
    prompt 
    | model 
    | parser 
    | RunnableParallel({
        'content': RunnablePassthrough(),
        'word_count': RunnableLambda(lambda x: len(x.split()))
    })
)
```

#### Pattern 2: Conditional Processing
```python
chain = (
    prompt 
    | model 
    | parser 
    | RunnableBranch(
        (lambda x: len(x) > 500, summarize_chain),
        RunnablePassthrough()
    )
)
```

#### Pattern 3: Multi-Path Generation
```python
chain = (
    prompt 
    | RunnableParallel({
        'summary': model | parser | RunnableLambda(summarize),
        'sentiment': model | parser | RunnableLambda(analyze_sentiment),
        'keywords': model | parser | RunnableLambda(extract_keywords)
    })
)
```

---

## 9. Future Reference

### How to Use This Project

This project is designed as a **personal reference guide** for understanding and implementing LangChain Runnables. When you need to:

- **Understand Runnables:** Read the concept explanations above
- **See Examples:** Look at the corresponding file (e.g., "I need RunnableParallel" → read `03_runnable_parallel_linkedinpost_and_tweet_gen.py`)
- **Learn from Scratch:** Start with the Jupyter notebooks in `01_runnable_from_scratch/`
- **Build Chains:** Refer to the flow diagrams and patterns
- **Debug Issues:** Check the comparison table to ensure you're using the right Runnable

### Key Files for Learning Journey

1. **Start Here:** `01_runnable_from_scratch/01_langchain_runnable_from_scratch.ipynb` - Basics of building chains
2. **Then Learn:** `01_runnable_from_scratch/02_standardizing_components_for_flexible_chains_from_scratch.ipynb` - Why Runnables matter
3. **Then Practice:** `02_runnable_sequence_joke_gen_and_explaination.py` through `07_LCEL.py` - Different Runnable patterns
4. **Reference:** This README - Concepts and patterns

### Revisiting Concepts

Months from now when you need to remember:
- **"How do I run multiple things in parallel?"** → RunnableParallel (File 03)
- **"How do I preserve an intermediate output?"** → RunnablePassthrough (File 04)
- **"How do I count words in a chain?"** → RunnableLambda (File 05)
- **"How do I make routing decisions?"** → RunnableBranch (File 06)
- **"How do I write cleaner chain code?"** → LCEL (File 07)

---

## Additional Resources

- **LangChain Official Docs:** https://python.langchain.com/
- **LCEL Documentation:** https://python.langchain.com/docs/expression_language/
- **Runnable Interface:** https://python.langchain.com/docs/expression_language/interface/

---

**Last Updated:** 2025-08-15  
**Purpose:** Personal learning reference for LangChain Runnable concepts and LCEL
