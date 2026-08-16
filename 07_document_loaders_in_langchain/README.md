# LangChain Document Loaders Quick Reference

This folder is a practical learning set for LangChain Document Loaders. It focuses on how different loaders read data from files, folders, PDFs, CSVs, and web pages and convert them into LangChain `Document` objects for use in LLM workflows.

This is a quick reference guide, not a replacement for the official LangChain documentation.

---

## What are Document Loaders?

Document Loaders are components that take raw data from a source and convert it into a list of LangChain `Document` objects.

Typical flow:

`Source data` → `Loader` → `Document objects` → `text splitters` → `embeddings` → `RAG / LLM workflow`

They are useful when you want to:

- read text from files
- process PDFs and CSVs
- load web pages into a pipeline
- prepare content for chunking, embeddings, and retrieval

---

## Why Document Loaders are used

A LangChain pipeline usually needs text in a consistent structure before it can be processed. A loader gives you that consistent structure.

The main benefit is that all data becomes easier to handle in the same way:

- text content is stored in `page_content`
- source information goes in `metadata`
- the content can be passed to prompts, chunkers, retrievers, or vector stores

---

## LangChain Document object

A `Document` is the core object returned by most loaders.

Typical shape:

```python
Document(
    page_content="actual text from the file",
    metadata={"source": "file.pdf", "page": 0}
)
```

Important parts:

- `page_content`: the actual text extracted from the source
- `metadata`: extra information such as file path, page number, URL, row number, etc.

This is important because LLM workflows often need both the content and the source metadata.

---

## `page_content` and `metadata`

These are the most important concepts to remember.

- `page_content` is the readable content you usually pass to a model or splitter
- `metadata` keeps source information and other useful context

Examples from these files:

- `TextLoader`: usually one document for one file, with metadata like source path
- `PyPDFLoader`: each PDF page becomes a document, with page number metadata
- `CSVLoader`: each row can become a separate document, with row metadata
- `WebBaseLoader`: the page content is extracted, with URL/source metadata

---

## Different loaders covered in this folder

### 1) TextLoader

What it does:
- Reads plain text files and converts them into `Document` objects.

When to use it:
- For `.txt` files such as notes, transcripts, chat logs, or plain text content.

Important concept:
- Usually one file becomes one `Document`.
- `encoding='utf-8'` is important for reading text correctly.

Important limitation:
- It is only for `.txt` or plain text content.

Example idea:

```python
loader = TextLoader('cricket.txt', encoding='utf-8')
docs = loader.load()
```

---

### 2) PyPDFLoader

What it does:
- Reads PDF files and extracts text page by page.

When to use it:
- For standard, text-based PDFs.

Important concept:
- Each page is often treated as its own `Document`.
- Metadata usually includes source and page number.

Important limitation:
- It is not ideal for scanned PDFs or highly complex layouts.
- For complex PDFs, other loaders may be better.

Example idea:

```python
loader = PyPDFLoader('file.pdf')
docs = loader.load()
```

---

### 3) DirectoryLoader

What it does:
- Loads multiple files from a folder automatically.

When to use it:
- When you have many documents in one directory and want a single pipeline.

Important concepts:
- `path`: folder to scan
- `glob`: which files to match
- `loader_cls`: which loader to use for each file

Examples of glob patterns:

- `*.txt` → text files in the current folder
- `**/*.txt` → text files in subfolders too
- `**/*.pdf` → PDF files recursively
- `**/*` → all files recursively

Important limitation:
- The right loader still has to match the file type.
- A folder may contain different file types and require different handling.

---

### 4) `load()` vs `lazy_load()`

These are very important patterns in LangChain.

`load()`:
- loads everything at once into memory
- returns a full list of `Document` objects
- good for small or medium data sizes

`lazy_load()`:
- loads documents one at a time as you iterate
- returns a generator/iterator
- better for large datasets and memory-sensitive workloads

In short:

- `load()` = eager loading
- `lazy_load()` = streaming / on-demand loading

This folder shows the difference clearly:

```python
docs = loader.load()

for doc in loader.lazy_load():
    print(doc.metadata)
```

---

### 5) WebBaseLoader

What it does:
- Fetches HTML from a URL and extracts the visible text content.

When to use it:
- For public web pages, blogs, news articles, or static content pages.

Important concept:
- It parses HTML and turns the page into a `Document`.
- The page content is usually a single document for the loaded URL.

Important limitation:
- It does not handle JavaScript-heavy pages well.
- It loads static HTML, not dynamic content produced after browser rendering.

---

### 6) CSVLoader

What it does:
- Reads a CSV file and turns each row into a `Document` object.

When to use it:
- When you want to process table-like data as documents for LLM use.

Important concept:
- By default, one row becomes one document.
- `page_content` contains the values from the row, usually with column names included.
- `metadata` stores the file source and row information.

Important limitation:
- Large CSV files can create a large number of documents.
- It is not meant for deeply nested structured data.

---

## Important parameters and concepts

### `encoding`
Used mainly with `TextLoader` to read files correctly. `utf-8` is a common choice.

### `path`
Used with `DirectoryLoader` to specify a folder.

### `glob`
Used with `DirectoryLoader` to match files by pattern.

### `loader_cls`
Tells `DirectoryLoader` which loader to use for each file type.

### `source`
A common metadata field showing where the content came from.

### `page`
Common in PDF metadata to indicate which page the document came from.

---

## Common workflow patterns in this project

The project mainly follows a simple pattern:

1. Create a loader for a file, folder, URL, or CSV
2. Call `load()` or iterate `lazy_load()`
3. Access `page_content` and `metadata`
4. Pass the content into a prompt or LLM

Example pattern:

```python
loader = TextLoader('cricket.txt', encoding='utf-8')
docs = loader.load()
result = docs[0].page_content
```

Another common usage is:

```python
loader = DirectoryLoader(path='books', glob='*.pdf', loader_cls=PyPDFLoader)
all_docs = loader.load()
```

---

## Loader comparison

- `TextLoader`: best for plain text files
- `PyPDFLoader`: best for standard text PDFs
- `DirectoryLoader`: best for loading many files from a folder
- `WebBaseLoader`: best for public webpages
- `CSVLoader`: best for tabular data rows

Quick rule of thumb:

- If the source is plain text, use `TextLoader`
- If the source is a PDF, use `PyPDFLoader` or another PDF-specific loader
- If the source is a folder, use `DirectoryLoader`
- If the source is a URL, use `WebBaseLoader`
- If the source is CSV, use `CSVLoader`

---

## Important advantages

- They standardize different data sources into `Document` objects
- They make it easy to send content into LangChain pipelines
- They fit naturally into retrieval and RAG workflows
- They simplify processing of large sets of documents

---

## Important limitations

- Some loaders are specialized and only work with certain file types
- Text extraction quality depends on source quality
- PDFs and web pages may need different loaders for better results
- Large datasets can be heavy if `load()` is used without care
- Static web pages are not the same as JavaScript-rendered content

---

## Things to remember

- Always check what the loader returns
- `Document.page_content` is usually what you want for LLMs
- `Document.metadata` is often just as valuable for traceability
- `load()` is convenient but memory-heavy
- `lazy_load()` is better when memory matters
- A `DirectoryLoader` does not magically make every file type readable; it depends on the correct loader class
- A loader is not the same as a splitter or retriever; it is the step that turns raw data into document-ready content

---

## Final takeaway

The key idea in this folder is simple:

Document Loaders convert raw sources into `Document` objects so that LangChain can process them consistently.

Once the content is loaded as `Document`s, you can do more useful work such as:

- chunking content
- embedding text
- storing in vector databases
- querying with LLMs
- building RAG-based applications

This folder is a good starting point for understanding that workflow in practice.
