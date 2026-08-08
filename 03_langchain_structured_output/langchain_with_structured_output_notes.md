# LangChain — `with_structured_output()` Notes

## What is `with_structured_output()`?

`with_structured_output()` is a LangChain method used to make an LLM return data in a **defined structure/schema** instead of ordinary free-form text.

```python
structured_model = model.with_structured_output(Review)
```

Common schema types:

- `TypedDict`
- `Pydantic`
- JSON Schema

---

## Two Important Strategies

The exact supported strategy depends on the model/provider, but conceptually there are two major approaches:

### 1. Function / Tool Calling

The schema is converted into a **tool/function definition** and provided to the model.

The model returns structured arguments, conceptually like:

```text
tool_call:
    name = "Review"
    arguments = {
        "summary": "...",
        "sentiment": "negative"
    }
```

LangChain then parses the tool-call arguments into the structured result.

### Flow

```text
LLM
 ↓
Function/Tool definition
 ↓
LLM generates tool call
 ↓
Structured arguments
 ↓
LangChain parses result
```

### Use when:

- The model supports tool/function calling.
- You want reliable schema-following.
- You are already working with tools or agents.
- You need structured arguments from the model.

**Think:**

> Function calling = LLM expresses structured output through a tool/function call.

---

## 2. JSON Mode

The model is instructed/configured to return its response as **JSON** instead of normal text.

Example:

```json
{
  "summary": "Hardware is good but software needs improvement.",
  "sentiment": "negative"
}
```

LangChain can then parse the JSON into the required structure.

### Flow

```text
LLM
 ↓
JSON response
 ↓
LangChain parser
 ↓
Structured result
```

### Use when:

- The model supports JSON mode.
- You only need structured JSON output.
- You don't need actual tool execution.
- You want a simple JSON-based response.

**Think:**

> JSON mode = LLM returns JSON directly.

---

# Function Calling vs JSON Mode

| | Function / Tool Calling | JSON Mode |
|---|---|---|
| Main idea | Output through a tool/function call | Output as JSON |
| Format | Tool call + arguments | JSON |
| Tool execution | Possible, but not automatic just because structured output is used | ❌ |
| Good for agents/tools | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| Structured extraction | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| Requires model support | Tool calling | JSON/structured-output support |
| Typical use | Tools, agents, structured arguments | Simple structured JSON |

---

## Important: `with_structured_output()` ≠ Tool Execution

This is an important distinction.

```python
structured_model = model.with_structured_output(Review)
```

does **not** mean that your model will execute a real function.

With function/tool-calling-based structured output, the model is using the **tool-call format as a mechanism for producing structured data**.

Actual tool execution is a separate concept used when building tool-calling applications or agents.

---

# Simple Mental Model

```text
with_structured_output()
          │
          ↓
   "Give me data in
    this structure"
          │
     ┌────┴────┐
     ↓         ↓
 Function    JSON
 Calling     Mode
     │         │
     ↓         ↓
 Tool-call   JSON
 arguments   response
     │         │
     └────┬────┘
          ↓
   LangChain parses it
          ↓
   Structured Python result
```

## ⭐ What a GenAI Student Should Remember

**`with_structured_output()`** → Used to get predictable structured data from an LLM.

**Function/Tool Calling** → The model expresses the structured output as a tool/function call with arguments.

**JSON Mode** → The model returns structured information as JSON.

**Pydantic / TypedDict / JSON Schema** → These define **what the structure should look like**.

### One-line summary

> **Schema defines the structure; `with_structured_output()` requests that structure; the model may use function/tool calling or JSON-based mechanisms to produce it.**
