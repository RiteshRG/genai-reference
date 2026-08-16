"""
WebBaseLoader

WebBaseLoader is a document loader in LangChain used to load and extract text content from
web pages (URLs).

It uses BeautifulSoup under the hood to parse HTML and extract visible text.

When to Use:
. For blogs, news articles, or public websites where the content is primarily text-based and
static.

Limitations:
. Doesn't handle JavaScript-heavy pages well (use SeleniumURLLoader for that).
. Loads only static content (what's in the HTML, not what loads after the page renders).
"""

from langchain_community.document_loaders import WebBaseLoader

# WebBaseLoader extracts text content from a webpage
# It uses BeautifulSoup to parse HTML and extract visible text
url = "https://www.flipkart.com/search?q=laptop&marketplace=FLIPKART&as-show=on"

# Create a loader for the URL
loader = WebBaseLoader(url)

# load() fetches the webpage and converts it to a Document object
# Returns: A list with one Document (the entire page as one document)
docs = loader.load()

# The Document contains:
#   - page_content: all visible text from the webpage
#   - metadata: {'source': 'url', 'title': 'page_title'}

#print(len(docs))  # Typically 1 (entire page as one document)

#print(docs[0].page_content)  # The extracted text from the webpage

"""
TASK: WebBaseLoader

Use WebBaseLoader to load content from a webpage and use an LLM to
answer questions based on that webpage.

Example:
    - What is the main topic of the page?
    - What are the key points?

Flow:
    Webpage → WebBaseLoader → Document → LLM → Answer
"""

from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model='llama-3.3-70b-versatile')

prompt = PromptTemplate(
    template="Answer the folloing question \n {question} from the following text - \n {text}",
    input_variables=['question', 'text']  # Variables to fill in the template
)

parser = StrOutputParser()

# The chain: PromptTemplate → ChatGroq LLM → StrOutputParser
# This pipeline takes questions and webpage content, then uses an LLM to answer
chain = prompt | model | parser

# Invoke the chain with:
#   - question: the query to answer about the webpage
#   - text: the webpage content loaded by WebBaseLoader
result = chain.invoke({
    'question': 'what products are listed and which is expensive one',
    'text': docs[0].page_content  # Pass the extracted webpage text
})

print(result)