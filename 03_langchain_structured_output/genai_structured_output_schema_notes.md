# GenAI Structured Output — Which Schema Should I Use?

When working with LLMs in LangChain, we can use **TypedDict, Pydantic, or JSON Schema** to define the structure we want from the model.

## 1. TypedDict

```python
from typing import TypedDict

class Review(TypedDict):
    summary: str
    sentiment: str

structured_model = model.with_structured_output(Review)
```

**What it does:**  
Defines the expected **structure and field types**.

**Use TypedDict when:**
- You want a simple schema.
- The output is straightforward.
- You don't need complex validation.
- You want lightweight Python code.
- You are learning or experimenting with structured output.

Example:

```python
class User(TypedDict):
    name: str
    age: int
```

Output:

```python
{
    "name": "Ritesh",
    "age": 25
}
```

> **Note:** TypedDict mainly describes the expected structure. It does not provide the rich runtime validation that Pydantic provides.

---

## 2. Pydantic ⭐ Recommended for Most Python Applications

```python
from pydantic import BaseModel, Field

class Review(BaseModel):
    summary: str = Field(description="Short summary of the review")
    sentiment: str = Field(description="positive, negative, or neutral")

structured_model = model.with_structured_output(Review)
```

**What it does:**  
Defines the schema **and provides validation**.

**Use Pydantic when:**
- Building a real Python application.
- You need runtime validation.
- You need required/optional fields.
- You need constraints.
- Your schema is more complex.
- You want field descriptions and clear validation errors.

Example:

```python
class User(BaseModel):
    name: str
    age: int = Field(gt=0)
    email: str
```

Pydantic can validate things such as:

```text
age > 0
name is present
email has the expected type
```

✅ For most production LangChain applications written in Python, **Pydantic is a strong default choice**.

---

## 3. JSON Schema

JSON Schema defines the structure using a **standard JSON/dictionary-based schema** rather than a Python class.

```python
schema = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string"
        },
        "sentiment": {
            "type": "string"
        }
    },
    "required": ["summary", "sentiment"]
}

structured_model = model.with_structured_output(schema)
```

**Use JSON Schema when:**
- You need a **language-independent schema**.
- The schema comes from an external system.
- You are building APIs or services.
- Multiple programming languages need to understand the same schema.
- You need direct control over the JSON Schema representation.

### Important: JSON Data vs JSON Schema

These are different:

**JSON data — actual data:**

```json
{
  "name": "Ritesh",
  "age": 25
}
```

**JSON Schema — rules describing the data:**

```json
{
  "type": "object",
  "properties": {
    "name": {"type": "string"},
    "age": {"type": "integer"}
  },
  "required": ["name", "age"]
}
```

So, if your Python application uses Pydantic, you can validate your data with Pydantic and then serialize it to JSON before sending it to another language or service.

---

## Quick Comparison

| Feature | TypedDict | Pydantic | JSON Schema |
|---|---|---|---|
| Easy to write | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| Python-friendly | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| Runtime validation | ❌ Limited | ✅ Strong | Depends on validator |
| Complex validation | ❌ | ✅ | ✅ |
| Field descriptions | Limited | ✅ Excellent | ✅ |
| Good for beginners | ✅ | ✅ | ⚠️ |
| Production Python apps | ✅ Simple cases | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| Language independent | ❌ | ❌ | ✅ |
| External API schemas | ⚠️ | ⚠️ | ⭐⭐⭐⭐⭐ |

---

## 🧠 Simple Rule to Remember

**TypedDict → Simple structure**

**Pydantic → Structure + validation**

**JSON Schema → Standard, language-independent schema**

### Recommendation

```text
Learning / simple output
        ↓
    TypedDict

Real Python application
        ↓
     Pydantic ⭐

External systems / APIs /
language-independent schema
        ↓
    JSON Schema
```

### Interview Answer

> **"I use TypedDict when I only need a simple structured output definition, Pydantic when I need strong Python-side validation and more complex constraints, and JSON Schema when I need a standard, language-independent schema or integration with external systems."**

### Key Takeaway

All three can define the **shape of structured output** for an LLM. The main difference is how much **validation, expressiveness, and interoperability** you need.

In LangChain, `with_structured_output()` is the key method that connects these schemas to the LLM's structured response.
