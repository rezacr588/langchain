# LangChain Microcourse with OpenRouter: Free AI-Powered Applications

This course teaches you how to build AI applications using LangChain, powered entirely by free models from OpenRouter. OpenRouter provides access to various AI models through an OpenAI-compatible API, allowing you to use LangChain's tools without API costs.

## Prerequisites

Before starting, ensure you have:

- Python 3.8 or higher installed
- Basic knowledge of Python programming
- Familiarity with command-line interfaces
- A free OpenRouter account (sign up at [openrouter.ai](https://openrouter.ai))

## Course Overview

- **Week 1**: Setup and Basic LLM Usage
- **Week 2**: Retrieval-Augmented Generation (RAG)
- **Week 3**: Tool Calling and Agents
- **Week 4**: Tracing, Evaluation, and Deployment

## Day 1: Setup

### Creating a Virtual Environment

First, create a virtual environment to isolate your project dependencies:

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### Installing Dependencies

Install the required packages:

```bash
pip install -U langchain langchain-openai langchain-community faiss-cpu sentence-transformers python-dotenv fastapi uvicorn
```

These packages provide:

- `langchain`: Core LangChain framework
- `langchain-openai`: OpenAI-compatible integrations (works with OpenRouter)
- `langchain-community`: Community-contributed components
- `faiss-cpu`: Vector database for similarity search
- `sentence-transformers`: Local embedding models
- `python-dotenv`: Environment variable management
- `fastapi` and `uvicorn`: Web framework for deployment

### Environment Configuration

Create a `.env` file in your project root:

```dotenv
OPENAI_API_KEY=sk-or-xxxxxxxxxxxx          # Your OpenRouter API key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
# Optional attribution headers (helps with OpenRouter rankings/analytics)
HTTP_REFERER=http://localhost:3000
X_TITLE=LangChain Microcourse
```

**Why this works**: OpenRouter's API is fully compatible with OpenAI's SDK. LangChain's `ChatOpenAI` class accepts a `base_url` parameter, allowing seamless integration with OpenRouter's endpoints.

## Day 2: Model Selection

Visit OpenRouter's [Models page](https://openrouter.ai/models) to explore available options.

### Choosing Free Models

1. Filter by **Pricing → FREE** to see cost-free options
2. For tool calling (Week 3): Also filter **Supported Parameters → tools**
3. Prefer *instruct* models for best LangChain compatibility

### Popular Free Models

- `meta-llama/llama-3.1-8b-instruct:free`: Good general-purpose model
- `microsoft/wizardlm-2-8x22b:free`: Strong reasoning capabilities
- `google/gemma-7b-it:free`: Google's lightweight model

### Attribution Headers

While optional, adding attribution headers helps OpenRouter's ecosystem:

- `HTTP_REFERER`: Your application's URL
- `X_TITLE`: A descriptive name for your project

## Episodes 1-3: Your First LangChain LLM

Create a Python script to test your OpenRouter setup:

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize the LLM
llm = ChatOpenAI(
    model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
    temperature=0.2,  # Low temperature for consistent responses
)

# Create a prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise tutor."),
    ("human", "Give me 3 goals to learn {topic} as valid JSON list.")
])

# Build the chain: prompt -> LLM -> output parser
chain = prompt | llm | StrOutputParser()

# Invoke the chain
result = chain.invoke({"topic": "LangChain basics"})
print(result)
```

### Understanding the Code

- **Environment Loading**: `load_dotenv()` reads your `.env` file
- **LLM Initialization**: `ChatOpenAI` with OpenRouter's base URL
- **Prompt Template**: Structures conversations with system and human messages
- **Chain Composition**: LangChain's LCEL (LangChain Expression Language) combines components
- **Output Parsing**: Converts LLM response to plain text

## Week 2: Embeddings and Retrieval-Augmented Generation (RAG)

### Local Embeddings

For cost-free embeddings, use Hugging Face models:

```python
from langchain_community.embeddings import HuggingFaceEmbeddings

# Initialize local embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

**Why local embeddings?**

- No API costs
- Works offline
- Consistent performance
- `all-MiniLM-L6-v2` is efficient and effective for most use cases

### Vector Store and Retrieval

```python
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Text splitting for better retrieval
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,      # Size of each text chunk
    chunk_overlap=40     # Overlap between chunks
)

# Load and split text (replace with your document loader)
with open("your_document.txt", "r") as f:
    text = f.read()

chunks = text_splitter.split_text(text)

# Create vector store
vectorstore = FAISS.from_texts(chunks, embedding=embeddings)

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
```

### RAG Chain

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# RAG prompt template
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "Use ONLY the context to answer. If information is missing, say 'I don't know'. Cite sources."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

# Format retrieved documents
def format_docs(docs):
    return "\n\n".join(
        f"[{i+1}] {doc.page_content[:500]}" 
        for i, doc in enumerate(docs)
    )

# Build RAG chain
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | rag_prompt
    | llm
    | StrOutputParser()
)

# Query the RAG system
answer = rag_chain.invoke("What is the main claim?")
print(answer)
```

### How RAG Works

1. **Retrieval**: Find relevant document chunks using vector similarity
2. **Augmentation**: Add retrieved context to the prompt
3. **Generation**: LLM generates answer based on context
4. **Citation**: Reference sources for transparency

## Week 3: Tool Calling and Agents

### Tool Definition

```python
from pydantic import BaseModel, Field

class Calculator(BaseModel):
    """Add two numbers together"""
    a: float = Field(description="First number")
    b: float = Field(description="Second number")

# Bind tools to LLM
llm_with_tools = llm.bind_tools([Calculator])

# Use the tool
response = llm_with_tools.invoke("Use the calculator to add 2 and 3")
print("Tool calls:", response.tool_calls)
print("Content:", response.content)
```

### Understanding Tool Calling

- **Tool Definition**: Pydantic models describe tool schemas
- **Binding**: `bind_tools()` enables function calling
- **Execution**: LLM decides when and how to use tools
- **Response**: Contains both tool calls and generated text

### Model Requirements

Ensure your chosen model supports tools by checking:

- OpenRouter's model filters: **Supported Parameters → tools**
- Test with simple tools before building complex agents

## Week 4: Tracing, Evaluation, and Deployment

### Tracing

LangChain provides built-in tracing for debugging:

```python
# Enable tracing (set environment variable)
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your_langchain_api_key"  # Optional
```

### FastAPI Deployment

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="LangChain RAG API")

class QueryRequest(BaseModel):
    question: str

@app.post("/ask")
async def ask_question(request: QueryRequest):
    answer = rag_chain.invoke(request.question)
    return {"answer": answer}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### Running the API

```bash
# Start the server
uvicorn main:app --reload

# Test the endpoint
curl -X POST "http://localhost:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is LangChain?"}'
```

## Common OpenRouter Gotchas

### Rate Limiting and Queueing

- **429 Errors**: Free models may queue during high demand
- **Solution**: Implement retry logic with exponential backoff
- **Alternative**: Choose less popular free models

### Attribution Headers (Optional)

- Headers are **optional** but recommended
- "Missing HTTP-Referer" warnings can be ignored
- Used for analytics and model provider rankings

### Tool Support

- Not all free models support function calling
- Always verify tool compatibility before building agents
- Use OpenRouter's model filters to find compatible models

### Model Availability

- Free models can change availability
- Monitor OpenRouter's status page
- Have backup models in your configuration

## Next Steps

1. Set up your environment following Day 1 instructions
2. Get your OpenRouter API key
3. Run the basic LLM example
4. Experiment with RAG using your own documents
5. Build a simple tool-enabled agent
6. Deploy your application with FastAPI

## Resources

- [OpenRouter Documentation](https://openrouter.ai/docs)
- [LangChain Documentation](https://python.langchain.com/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

Happy building with LangChain and OpenRouter!
