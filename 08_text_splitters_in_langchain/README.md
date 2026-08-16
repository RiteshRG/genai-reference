# LangChain Text Splitters Learning Module

## 📚 Project Overview

This module is a comprehensive learning resource for understanding **text splitters in LangChain**. Text splitters are essential tools in GenAI/LLM applications that break large documents into manageable chunks suitable for processing by language models.

### Why Text Splitters Matter in GenAI Development

- **LLMs have limited context windows**: Models like GPT-4 can process only ~8K-128K tokens. Large documents must be split.
- **RAG (Retrieval-Augmented Generation)**: Splitting and embedding documents enables semantic search and knowledge retrieval.
- **Vector databases**: Text is chunked, embedded into vectors, and stored for similarity search.
- **Processing efficiency**: Smaller, well-chunked documents lead to better retrieval quality and lower costs.

---

## 📂 Topics Covered

This folder contains four different text splitting strategies:

| File | Splitter | Splitting Basis | Complexity | Best For |
|------|----------|-----------------|-----------|----------|
| `01_length_based_text_spliter.py` | `CharacterTextSplitter` | Fixed character count | ⭐ Simplest | Quick prototyping, simple texts |
| `02_text_structure_based_text_spliter.py` | `RecursiveCharacterTextSplitter` | Natural text structure (paragraphs → lines → words) | ⭐⭐ Moderate | Most documents, structured text |
| `03_document_structure_based_text_splitter.py` | `RecursiveCharacterTextSplitter.from_language()` | Language/format-specific structure (code, Markdown) | ⭐⭐ Moderate | Code, Markdown, format-specific content |
| `04_semantic_meaning_based_text_splitter.py` | `SemanticChunker` | Semantic similarity (embeddings-based) | ⭐⭐⭐ Advanced | Semantic accuracy critical, complex documents |

---

## 🎯 Text Splitter Comparison

### Conceptual Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                   TEXT SPLITTER DECISION TREE                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  START: Need to split a document?                               │
│    │                                                             │
│    ├─→ Is semantic accuracy CRITICAL?                           │
│    │   YES: Use SemanticChunker (04) ✓                          │
│    │   NO:  Continue...                                         │
│    │                                                             │
│    └─→ Is it CODE or format-specific?                           │
│        YES: Use Language-specific splitting (03) ✓              │
│        NO:  Continue...                                         │
│                                                                   │
│            Is text WELL STRUCTURED?                             │
│            YES: Use RecursiveCharacterTextSplitter (02) ✓        │
│            NO:  Use CharacterTextSplitter (01)                  │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

### Detailed Comparison Table

| Feature | CharacterTextSplitter | RecursiveCharacterTextSplitter | Language-Specific | SemanticChunker |
|---------|----------------------|-------------------------------|--------------------|-----------------|
| **Splitting Basis** | Fixed characters | Text structure hierarchy | Code/format structure | Semantic meaning |
| **Uses Embeddings?** | ❌ No | ❌ No | ❌ No | ✅ Yes |
| **Chunk Sizes** | Predictable | Predictable | Predictable | Variable |
| **Context Preservation** | Poor | Good | Excellent | Excellent |
| **Words Preserved?** | ❌ Can break words | ✅ Keeps words | ✅ Respects code structure | ✅ Yes |
| **Speed** | ⚡ Very Fast | ⚡ Fast | ⚡ Fast | 🐢 Slow |
| **Computational Cost** | None | None | None | Expensive (embeddings) |
| **Learning Curve** | Easy | Easy | Medium | Advanced |
| **Best For** | Simple texts, quick prototyping | Most general-purpose use | Code, Markdown, structured formats | Semantic-critical applications |
| **Worst For** | Structured documents | None (quite versatile) | Plain text | Real-time, resource-constrained apps |

---

## 🔄 Splitting Strategies & Hierarchies

### 1. CharacterTextSplitter (01)
**Strategy**: Naive character-count based splitting

```
Input: "ABCDEFGHIJKLMNOPQRST"
        
With chunk_size=10, chunk_overlap=0, separator='':
        
Result: ["ABCDEFGHIJ", "KLMNOPQRST"]
         ^---------^ ^-----------^
        Chunk 1     Chunk 2      (May break words!)
```

**Hierarchy**: None (just counts characters)

**Critical Limitation**: Can break words/sentences in the middle:
```
"The quick brown fox..." → ["The quick b", "rown fox..."]
                             ❌ Word "brown" is broken!
```

---

### 2. RecursiveCharacterTextSplitter (02)
**Strategy**: Hierarchical splitting respecting text structure

```
Splitting Hierarchy (tried in order):
┌──────────────────────────────────┐
│ 1. Try splitting by "\n\n"       │ (paragraph breaks)
│    If chunk ≤ chunk_size → Done  │
│    If chunk > chunk_size → ↓      │
├──────────────────────────────────┤
│ 2. Try splitting by "\n"         │ (line breaks)
│    If chunk ≤ chunk_size → Done  │
│    If chunk > chunk_size → ↓      │
├──────────────────────────────────┤
│ 3. Try splitting by " "          │ (word boundaries)
│    If chunk ≤ chunk_size → Done  │
│    If chunk > chunk_size → ↓      │
├──────────────────────────────────┤
│ 4. Split by "" (character level) │ (last resort, rare)
└──────────────────────────────────┘
```

**Philosophy**: "Keep chunks as large as possible while respecting natural boundaries."

**Example**:
```
Input: "The quick brown fox jumps. It is fast."
chunk_size = 20

Step 1: "\n\n" → No paragraph breaks
Step 2: "\n" → No line breaks
Step 3: " " → Split at word boundaries
       
Result: ["The quick brown fox", "jumps. It is fast."]
         ✅ Words preserved, semantic integrity maintained
```

---

### 3. Language-Specific Splitting (03)
**Strategy**: Hierarchy optimized for specific programming languages

```
Python Hierarchy:
┌─────────────────────────────┐
│ 1. "\nclass "               │ Keep classes together
├─────────────────────────────┤
│ 2. "\ndef "                 │ Keep functions together
├─────────────────────────────┤
│ 3. "\n\n"                   │ Paragraph breaks
├─────────────────────────────┤
│ 4. "\n"                     │ Line breaks
├─────────────────────────────┤
│ 5. " "                      │ Word boundaries
├─────────────────────────────┤
│ 6. ""                       │ Character level
└─────────────────────────────┘
```

**Why different from generic splitting?**
```
Code Structure:
class Calculator:
    def add(self, a, b):
        return a + b
    
    def subtract(self, a, b):
        return a - b

Generic RecursiveCharacterTextSplitter might split:
["class Calculator:", "def add(self, a, b):", "return a +", "b"]
❌ Breaks code semantics, function logic split across chunks

Language-Specific Splitting (Python):
["class Calculator:", "    def add(self, a, b):", "        return a + b", "    def subtract(self, a, b):", "        return a - b"]
✅ Respects class/function boundaries, code logic stays together
```

---

### 4. SemanticChunker (04)
**Strategy**: Meaning-based splitting using embeddings

```
Semantic Splitting Process:
┌─────────────────────────────────────────┐
│ Step 1: Split text into sentences       │
├─────────────────────────────────────────┤
│ Sent 1: "Farming involves..."           │
│ Sent 2: "Crops grow in fields..."       │
│ Sent 3: "Cricket is a sport..."         │
│ Sent 4: "IPL is popular..."             │
│ Sent 5: "Terrorism threatens peace..."  │
│ Sent 6: "Security is important..."      │
├─────────────────────────────────────────┤
│ Step 2: Embed each sentence             │
│ Each sentence → 384-dim vector          │
├─────────────────────────────────────────┤
│ Step 3: Calculate distances             │
│ Distance(1,2) = 0.15 ✓ Similar          │
│ Distance(2,3) = 2.5 ❌ Different        │
│ Distance(3,4) = 0.2 ✓ Similar           │
│ Distance(4,5) = 2.8 ❌ Different        │
│ Distance(5,6) = 0.3 ✓ Similar           │
├─────────────────────────────────────────┤
│ Step 4: Create chunks at breakpoints    │
│ (where distance exceeds threshold)      │
└─────────────────────────────────────────┘

Result:
├─ Chunk 1: [Sent 1, 2] (Farming/agriculture topic)
├─ Chunk 2: [Sent 3, 4] (Cricket/sports topic)
└─ Chunk 3: [Sent 5, 6] (Terrorism/security topic)

✅ Each chunk is semantically coherent
✅ Topic boundaries preserved
```

---

## ⚙️ Important Parameters

### Universal Parameters

| Parameter | Type | Default | Effect | Notes |
|-----------|------|---------|--------|-------|
| `chunk_size` | int | 4000 | Maximum chunk size (characters or tokens) | Larger = fewer chunks, may exceed LLM context; Smaller = more granular but context loss |
| `chunk_overlap` | int | 200 | Characters/tokens repeated between consecutive chunks | Preserves context at boundaries; trade-off between redundancy and context |
| `separator` | str | Varies | Where the splitter prefers to split | CharacterTextSplitter: single separator; RecursiveCharacterTextSplitter: hierarchy |

### CharacterTextSplitter Specific

```python
CharacterTextSplitter(
    chunk_size=1000,      # Maximum chunk size
    chunk_overlap=200,    # Overlap amount
    separator="\n\n"      # Preferred split point (single separator only)
)
```

### RecursiveCharacterTextSplitter Specific

```python
RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]  # Hierarchy of separators
)
```

### Language-Specific Splitting

```python
RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,  # Language enum
    chunk_size=1000,
    chunk_overlap=200,
    # Separators automatically chosen based on language
)
```

Supported languages: PYTHON, JAVASCRIPT, JAVA, CPP, GO, RUST, MARKDOWN, HTML, and more.

### SemanticChunker Specific

```python
SemanticChunker(
    embeddings=HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ),
    breakpoint_threshold_type="standard_deviation",  # or "percentile"
    breakpoint_threshold_amount=1                    # Threshold value
)
```

**Threshold Types**:
- `"standard_deviation"`: Threshold = mean + (std_dev × amount)
  - `amount=0.5`: More lenient (more chunks)
  - `amount=1.0`: Moderate (recommended default)
  - `amount=2.0`: Strict (fewer chunks)
  
- `"percentile"`: Threshold = (amount)th percentile of distances
  - `amount=50`: Median distance threshold
  - `amount=75`: 75th percentile (stricter)
  - `amount=90`: 90th percentile (very strict)

---

## 📊 Semantic Splitting Details (Advanced)

### How Embeddings Work

```
Embedding Model: sentence-transformers/all-MiniLM-L6-v2

Input Sentence:
"Python is a programming language widely used in AI."
        ↓
Embedding Model (converts text to vector)
        ↓
Output Vector (384 dimensions):
[0.234, -0.567, 0.123, ..., 0.891]  ← Each number represents a semantic feature
```

### Semantic Distance Calculation

```
Sentence A: "Farmers work in fields."
Vector A:   [0.2, -0.5, 0.1, ...]
            
Sentence B: "Crops grow in soil."
Vector B:   [0.18, -0.48, 0.12, ...]

Distance = Cosine Similarity between A and B
         = 0.987  (Very similar, 0 = totally different, 1 = identical)
         
This small distance means: KEEP IN SAME CHUNK ✓

---

Sentence C: "Cricket is a sport."
Vector C:   [0.8, 0.2, -0.1, ...]

Distance = Cosine Similarity between B and C
         = 0.15  (Very different!)
         
This large distance means: CREATE CHUNK BOUNDARY ✓
```

### Threshold Decision Logic

```
With breakpoint_threshold_type="standard_deviation", breakpoint_threshold_amount=1:

1. Calculate all inter-sentence distances: [0.15, 2.5, 0.2, 2.8, 0.3]
2. Compute mean = 1.19
3. Compute std_dev = 1.31
4. Threshold = mean + (1.0 × std_dev) = 1.19 + 1.31 = 2.5

5. Compare each distance to threshold:
   - 0.15 < 2.5 → Same chunk ✓
   - 2.5 ≥ 2.5 → BREAKPOINT ✗ (new chunk starts)
   - 0.2 < 2.5 → Same chunk ✓
   - 2.8 ≥ 2.5 → BREAKPOINT ✗ (new chunk starts)
   - 0.3 < 2.5 → Same chunk ✓
```

### Trade-offs & Computational Cost

| Aspect | Cost/Impact |
|--------|------------|
| Embedding Model Download | ~100-500 MB (one-time) |
| Embedding Inference | ~100-500ms per document (depends on size) |
| Memory | Moderate (stores embeddings) |
| Network Calls | None (if using local models) |
| Speed vs CharacterTextSplitter | 50-100× slower |
| **When Worth It** | RAG systems, semantic search, content curation |
| **When NOT Worth It** | Real-time apps, simple docs, resource-limited environments |

---

## 🚀 Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup on Windows PowerShell

#### 1. Create Virtual Environment

```powershell
# Navigate to the project folder
cd "C:\Users\Ritesh gawade\OneDrive\Desktop\MSC AI\08_text_splitters_in_langchain"

# Create virtual environment
python -m venv spliterenv
```

#### 2. Activate Virtual Environment

```powershell
# Activate the virtual environment
.\spliterenv\Scripts\Activate.ps1

# You should see (spliterenv) at the start of your PowerShell prompt
# If you get an execution policy error, run:
# Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

#### 3. Install Dependencies

```powershell
# Upgrade pip
python -m pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

#### 4. Run Examples

```powershell
# Run any example
python 01_length_based_text_spliter.py
python 02_text_structure_based_text_spliter.py
python 03_document_structure_based_text_splitter.py
python 04_semantic_meaning_based_text_splitter.py
```

#### 5. Deactivate Virtual Environment (when done)

```powershell
deactivate
```

---

## 📋 Requirements

### Dependencies

This project uses the following packages:

- **langchain-text-splitters**: Core text splitting functionality
- **langchain-community**: Document loaders and utilities
- **langchain-experimental**: Experimental features (SemanticChunker)
- **langchain-huggingface**: Hugging Face integration for embeddings
- **pypdf**: PDF document loading (for example 01)

### Installing Dependencies

See `requirements.txt` for the complete list with versions.

```powershell
pip install -r requirements.txt
```

---

## 📖 How Each Example Works

### 01_length_based_text_spliter.py

**Concept**: Splits a PDF by fixed character count without regard for text structure.

**Key Code**:
```python
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    chunk_size=100,        # Max 100 characters per chunk
    chunk_overlap=0,       # No overlap
    separator=''           # Split purely by character count
)

docs = loader.load()                    # Load PDF
result = splitter.split_documents(docs) # Split into chunks
```

**What Happens**:
- PDF is loaded into memory
- Split into 100-character chunks
- May break words/sentences at arbitrary points
- Good for: Quick prototyping, simple understanding
- Bad for: Production RAG systems (loses semantic meaning)

---

### 02_text_structure_based_text_spliter.py

**Concept**: Splits text while respecting paragraph/line/word structure.

**Key Code**:
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
)

chunks = splitter.split_text(text)  # Returns list of text strings
```

**What Happens**:
- Text is analyzed for natural boundaries
- Tries to split at paragraph breaks first
- Falls back to line, word, character levels as needed
- Respects word boundaries → no broken words
- **Most commonly used splitter** in production

**Example Output**:
```
Input: "Space exploration has led to incredible discoveries... 
         [180 chars total]"
         
With chunk_size=100:
Output: ["Space exploration has led to incredible scientific 
          discoveries. From landing on the Moon to exploring...",
          "Mars, humanity continues to push the boundaries of 
          what's possible beyond our planet. These missions have..."]
```

---

### 03_document_structure_based_text_splitter.py

**Concept**: Uses language-specific separator hierarchies for code and formatted documents.

**Key Code**:
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,  # Optimized for Python code
    chunk_size=100,
    chunk_overlap=0,
)

chunks = splitter.split_text(code_or_markdown)
```

**What Happens**:
- Uses language-specific separator hierarchy
- Python: Keeps `class` and `def` blocks together
- Respects code structure and semantics
- Better for: Code snippets, Markdown, technical documentation
- Example: `from_language(Language.MARKDOWN)` for Markdown documents

---

### 04_semantic_meaning_based_text_splitter.py

**Concept**: Splits text based on semantic meaning changes using embeddings.

**Key Code**:
```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

splitter = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)

docs = splitter.create_documents([text])
```

**What Happens**:
1. Text is split into sentences
2. Each sentence is embedded (converted to vector)
3. Semantic distances between consecutive sentences are calculated
4. Breakpoints are created where distance exceeds threshold
5. Result: Semantically coherent chunks

**Example Output**:
```
Input: "Farmers work in fields. Crops grow. 
        Cricket is popular. Terrorism is dangerous."

Semantic Chunks:
- Chunk 1: "Farmers work in fields. Crops grow."
  (Agriculture topic)
  
- Chunk 2: "Cricket is popular."
  (Sports topic)
  
- Chunk 3: "Terrorism is dangerous."
  (Security topic)
```

---

## ⚠️ Important Notes & Limitations

### CharacterTextSplitter (01)
- ❌ **Not recommended for production RAG**
- ❌ Breaks words/sentences mid-stream
- ✅ Good for understanding the basics
- ✅ Fastest option

### RecursiveCharacterTextSplitter (02)
- ✅ **Recommended for most use cases**
- ✅ Balances speed and quality
- ⚠️ Chunk sizes may vary based on content structure
- ✅ Zero computational overhead

### Language-Specific Splitting (03)
- ✅ **Best for code and formatted documents**
- ✅ Respects document structure
- ⚠️ Only works with supported languages
- ⚠️ Hierarchies are built-in, cannot customize easily

### SemanticChunker (04)
- ✅ **Best semantic accuracy**
- ⚠️ **Still experimental** (from langchain-experimental)
- ❌ Much slower than other splitters
- ❌ Requires computational resources for embeddings
- ⚠️ Variable chunk sizes (may not be uniform)
- ⚠️ API may change in future versions
- ✅ Excellent for RAG systems where accuracy is critical

### Known Issues & Observations

**SemanticChunker Parameter Typo** (File 04):
The code contains `breadkpoint_threshold_type` which appears to be a typo (should be `breakpoint_threshold_type`). The parameter name in LangChain may have changed or this is a deprecated/experimental API variation. When running the example, monitor for deprecation warnings or parameter errors.

---

## 🎓 Learning Path

### Beginner
1. Start with `01_length_based_text_spliter.py` - Understand basic concept
2. Read the comments explaining `chunk_size` and `chunk_overlap`
3. Modify `chunk_size` and `chunk_overlap` values to see effects
4. Observation: Which chunks are meaningful? Which are broken?

### Intermediate
1. Move to `02_text_structure_based_text_spliter.py`
2. Understand the separator hierarchy
3. Compare output with Example 01 - notice better meaning preservation
4. Experiment with different `chunk_size` values
5. Recommendation: Use this for most production applications

### Advanced
1. Study `03_document_structure_based_text_splitter.py`
2. Understand language-specific hierarchies
3. Experiment with different `Language` enums
4. Build custom document processors

### Expert
1. Dive into `04_semantic_meaning_based_text_splitter.py`
2. Understand embeddings and semantic distances
3. Experiment with different `breakpoint_threshold_amount` values
4. Fine-tune for your specific RAG pipeline
5. Measure RAG performance (retrieval accuracy) with different parameters

---

## 📌 Quick Reference: Choosing a Splitter

```python
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter, Language
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# Simple text, prototype:
CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

# Most use cases (production RAG):
RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

# Code or formatted documents:
RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=1000,
    chunk_overlap=200
)

# Semantic accuracy critical:
SemanticChunker(
    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)
```

---

## 🔗 Resources

- [LangChain Text Splitters Documentation](https://python.langchain.com/docs/modules/data_connection/document_transformers/)
- [Hugging Face Embeddings](https://huggingface.co/models?pipeline_tag=sentence-similarity)
- [Semantic Chunker (Experimental)](https://github.com/langchain-ai/langchain/tree/master/libs/experimental)
- [RAG Best Practices](https://python.langchain.com/docs/use_cases/question_answering/quickstart)

---

## 📝 Notes for Future Reference

- **Chunk size tuning**: Start with 500-1000 characters; adjust based on RAG performance metrics (retrieval accuracy, latency).
- **Overlap recommendation**: Use 10-20% of chunk_size (e.g., chunk_size=1000 → overlap=100-200).
- **Semantic splitting trade-off**: Use when RAG accuracy is more important than speed; not suitable for real-time applications.
- **Document format matters**: Markdown, HTML, code require language-specific splitters for best results.
- **Testing strategy**: For each splitter, visualize chunks to ensure they're semantically coherent.

---

**Created**: August 2026  
**Purpose**: GenAI/LangChain Learning & Reference Guide  
**Status**: Complete Learning Module
