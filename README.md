# Zorvex AI Assistant

Zorvex AI Assistant is a Python learning project that evolves a simple LLM chat loop into a conversational, tool-enabled AI agent with a small retrieval-augmented knowledge base. It runs in the terminal and uses an OpenAI-compatible chat and embeddings API.

The repository is primarily a **development lab** for understanding modern LLM application patterns: conversation state, system instructions, function/tool calling, streamed responses, chained tool execution, embeddings, cosine similarity, document chunking, and cached vector search.

> **Project status:** The core terminal assistant and RAG workflow are implemented. There is no web UI, REST API, database, authentication system, automated test suite, dependency manifest, or deployment configuration yet.

## Why This Project Exists

General-purpose chat models can answer many questions, but they do not inherently know about organization-specific policies or private documents. They also need to be guided when an answer should come from an external action or a verified source.

This project explores a practical answer to that problem: combine a conversational model with:

- **Tool calling** for current time, location, weather, and document search.
- **Retrieval-augmented generation (RAG)** for Zorvex employee information stored in local text files.
- **Source-aware prompts** that require the model to cite the retrieved document and chunk.
- **Streaming output** so text and tool calls can be processed incrementally.

The knowledge base is fictional sample data for a fictitious company, Zorvex Technologies. It covers leave, HR, hiring, medical, incident response, technical operations, and travel expenses.

## Implemented Features

### Terminal conversation

- Interactive prompt loop using `input()`.
- In-memory conversation history across turns.
- `exit` or `quit` to stop the process.
- Configurable system prompt that identifies Zorvex-specific questions and requires evidence-based answers.
- A maximum of five agent/tool iterations per user turn.

### Streaming

- Streams assistant text chunks directly to the terminal.
- Collects streamed function-call fragments, including call IDs, names, and arguments.
- Reconstructs tool-call objects before dispatching them.

### Tool calling

The agent currently exposes four tools:

| Tool | Implementation | Purpose |
| --- | --- | --- |
| `get_current_time` | `tools.py` | Returns local system date and time as `YYYY-MM-DD HH:MM:SS`. |
| `get_city_weather` | `tools.py` | Calls `wttr.in` and returns a short weather response for a city. |
| `get_my_city` | `tools.py` | Returns the project-defined city, `Pune, India`. |
| `search_knowledge_base` | `tools.py` + `rag.py` | Searches the local knowledge base and returns the two most relevant chunks. |

Unknown tools and invalid JSON/function arguments are converted into tool result strings instead of terminating the process.

### Retrieval-augmented generation

- Loads all `.txt` documents from `knowledge base/`.
- Splits each document at blank lines, then splits paragraphs into 500-character chunks.
- Generates 768-dimensional embeddings for every chunk.
- Stores the text, source, chunk ID, and embedding in `knowledge base/vector_store.json`.
- Reuses the committed vector store instead of regenerating embeddings at startup.
- Generates an embedding for a user query and compares it with stored chunk embeddings using cosine similarity.
- Returns the highest-ranked chunks to the model as tool output.

The current knowledge base contains 32 chunks across seven documents.

## Technology Stack

| Area | Technology |
| --- | --- |
| Language | Python 3 |
| LLM and embeddings client | `openai` Python SDK |
| Environment configuration | `python-dotenv` |
| Vector math | `NumPy` |
| Weather integration | HTTP GET to `wttr.in` via `requests` |
| Embedding and chat backend | Any OpenAI-compatible endpoint configured through environment variables |
| Storage | Local text files plus a committed JSON vector store |

This repository has no `requirements.txt`, `pyproject.toml`, or other dependency manifest. The setup instructions below list dependencies inferred from the imports.

## System Architecture

```mermaid
flowchart TD
    U[User at terminal] --> A[simple_ai_assistant.py]
    A -->|Chat messages + tool schemas| C[OpenAI-compatible chat API]
    C -->|Streamed text or tool calls| A

    A -->|Function name + JSON arguments| T[tools.py]
    T -->|Time / city| L[Local functions]
    T -->|City weather| W[wttr.in HTTP service]
    T -->|Policy or document query| R[rag.py]

    R -->|Load committed cache| V[knowledge base/vector_store.json]
    R -->|Cosine similarity over chunks| V
    R -->|Query embedding| E[OpenAI-compatible embeddings API]
    R -->|Top matching chunks| T
    T -->|Tool result| A
    A -->|Tool result appended to conversation| C
```

### Module Responsibilities

- `simple_ai_assistant.py` — application entry point, system prompt, streaming parser, conversation history, and agent loop.
- `tools.py` — tool definitions, tool dispatch, argument validation, external weather request, and RAG integration.
- `rag.py` — document loading, chunking, embedding generation, vector-store caching, and cosine-similarity search.
- `Utilities/utilities.py` — optional debug logging controlled by `DEBUG=true`.
- `knowledge base/*.txt` — source documents used for retrieval.
- `knowledge base/vector_store.json` — precomputed chunk embeddings.
- `Code Snippets/*.py` — exploratory implementations and examples for embeddings, streaming, document search, and chunked search.

## Application Workflow

1. The program loads environment variables and creates an OpenAI-compatible client.
2. It initializes an in-memory conversation containing a Zorvex-specific system prompt.
3. The user enters a prompt.
4. The assistant sends the conversation to the chat model with the available function schemas.
5. The model either:
   - streams a normal answer; or
   - requests one or more tools.
6. Streamed tool calls are reconstructed from fragments.
7. The agent executes each tool and appends both the assistant tool call and tool result to conversation history.
8. The agent sends the updated history back to the model and repeats up to five times.
9. If no tool call is requested, the streamed response is printed to the terminal.
10. For company-related questions, the model is instructed to search the knowledge base first and answer only from returned passages.

```mermaid
sequenceDiagram
    participant User
    participant Agent as simple_ai_assistant.py
    participant Model as OpenAI-compatible API
    participant Tools as tools.py
    participant RAG as rag.py

    User->>Agent: Enter question
    Agent->>Model: Conversation history + tool schemas
    Model-->>Agent: Streamed text and/or tool calls

    alt Tool calls requested
        Agent->>Tools: Dispatch tool call(s)
        opt Knowledge-base query
            Tools->>RAG: Search query
            RAG-->>Tools: Ranked chunks
        end
        Tools-->>Agent: Tool result
        Agent->>Model: Conversation history + tool result
        Model-->>Agent: Final or additional streamed tool calls
    else Direct answer
        Model-->>Agent: Streamed answer
        Agent-->>User: Printed answer
    end
```

## Repository Structure

```text
AI-Assistant-To-AI-Agent/
├── simple_ai_assistant.py       # Interactive agent entry point
├── tools.py                     # Tool schemas and dispatch logic
├── rag.py                       # Chunking and vector-search implementation
├── Utilities/
│   └── utilities.py             # Optional DEBUG logging
├── knowledge base/
│   ├── *.txt                    # Fictional Zorvex source documents
│   └── vector_store.json        # Cached chunk embeddings
├── Code Snippets/
│   ├── test_embeddings.py
│   ├── semantic_search_test.py
│   ├── doc_search.py
│   ├── chunk_search.py
│   ├── stream_test.py
│   └── stream_tool_test.py
└── .gitignore
```

## Development Journey

The repository contains 20 commits on `main`, showing a clear progression from one-shot chat to a streaming RAG agent.

| Phase | Development milestone |
| --- | --- |
| Initial chat (Dec. 23, 2026) | Created `simple_ai_assistant.py` with a basic call to a local OpenAI-compatible model. |
| Configuration and conversation (Dec. 23, 2026) | Moved endpoint and model settings toward environment variables, added a `.env` workflow, appended conversation history, added a system prompt, and removed committed secrets. |
| First tool calling (Dec. 24–25, 2026) | Added a `get_current_time` tool, parameterized `get_city_weather`, and added a hard-coded `get_my_city` tool. |
| Agent loop (Dec. 25, 2026) | Introduced chained tool execution with a five-step limit and tool-result messages. |
| Modularity and diagnostics (Dec. 26, 2026) | Added `tools.py` dispatch separation and a `DEBUG`-controlled logging utility. |
| Streaming (Dec. 26–27, 2026) | Added standalone streaming examples and then implemented streamed text plus reconstructed streamed tool calls in the main loop. |
| Interrupt handling (Dec. 27, 2026) | Added exception handling around streamed chat processing. |
| Embedding experiments (Dec. 27, 2026) | Added embedding API tests, cosine-similarity experiments, and whole-document semantic search. |
| Knowledge base (Dec. 27–28, 2026) | Added seven fictional Zorvex policy and incident documents. |
| Chunking and caching (Dec. 28, 2026) | Added 500-character paragraph chunking and a persistent JSON vector store. |
| RAG integration (Dec. 28, 2026) | Added `rag.py`, registered `search_knowledge_base`, and made Zorvex policy questions evidence-dependent. |

The development history is intentionally exploratory: the `Code Snippets` folder preserves intermediate implementation patterns rather than representing a final separate application.

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/GaurangMundhra/AI-Assistant-To-AI-Agent.git
cd AI-Assistant-To-AI-Agent
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the required packages

There is no dependency manifest, so install the imports explicitly:

```bash
python3 -m pip install openai python-dotenv numpy requests
```

### 4. Create a `.env` file

Create `.env` in the repository root. The committed `.gitignore` excludes `.env` and other secret-bearing environment files.

```dotenv
OPENAI_API_BASE_URL=<your-openai-compatible-base-url>
OPENAI_API_KEY=<your-api-key>
OPENAI_API_MODEL=<your-chat-model-name>
OPENAI_EMBEDDINGS_MODEL=<your-embeddings-model-name>
VECTOR_STORE_FILE=knowledge base/vector_store.json
DEBUG=false
```

Do not commit real API credentials.

`VECTOR_STORE_FILE` is required by `rag.py` at runtime. A relative path is resolved relative to the process working directory. Using `knowledge base/vector_store.json` as shown works from the repository root.

The `knowledge base/vector_store.json` file contains embeddings generated with the embedding model used during development. Using a different embedding model will require regenerating the file; otherwise, cosine similarity can be calculated but the query and cached vectors may come from incompatible embedding spaces.

## Run the Assistant

From the repository root:

```bash
python3 simple_ai_assistant.py
```

Example session:

```text
Gaurang: What is Zorvex's maternity leave policy?

Assistant: Maternity leave is 26 weeks of paid leave. (leave_policy.txt #leave_policy.txt_chunk_4)

Gaurang: quit
Exiting the assistant. Goodbye!
```

Because the model chooses tools, the exact streamed content and source citation may vary. Company answers depend on the quality of the retrieval and the model's instruction-following behavior.

## Environment Variables

| Variable | Required | Used by | Purpose |
| --- | --- | --- | --- |
| `OPENAI_API_BASE_URL` | Yes | Main agent and RAG | Base URL for the OpenAI-compatible API. |
| `OPENAI_API_KEY` | Yes | Main agent and RAG | API credential. |
| `OPENAI_API_MODEL` | Yes | Main agent | Chat/completion model name. |
| `OPENAI_EMBEDDINGS_MODEL` | Yes for RAG generation/search | RAG | Embedding model name. |
| `VECTOR_STORE_FILE` | Yes | RAG | Path to the cached chunk JSON. |
| `DEBUG` | No | Logging utility | Set to `true` for debug log output. |

`KB_FOLDER` is read by some code snippets but is not required by the main `rag.py`, which hardcodes the repository-local `knowledge base` directory.

## Running the Experiments

The experimental scripts demonstrate individual concepts and execute work immediately when run.

```bash
python3 "Code Snippets/test_embeddings.py"
python3 "Code Snippets/semantic_search_test.py"
python3 "Code Snippets/stream_test.py"
```

Document-search snippets require `OPENAI_API_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_EMBEDDINGS_MODEL`, and `KB_FOLDER` values in `.env`.

Examples:

```dotenv
KB_FOLDER=knowledge base
VECTOR_STORE_FILE=knowledge base/vector_store.json
```

Run the chunked search experiment from the repository root:

```bash
python3 "Code Snippets/chunk_search.py"
```

This script may regenerate and save the vector store if `VECTOR_STORE_FILE` does not exist.

## API and Integration Behavior

This project does not expose an HTTP API. Its external interfaces are:

- An OpenAI-compatible chat completions endpoint.
- An OpenAI-compatible embeddings endpoint.
- `https://wttr.in/<city>?format=3` for weather text.

The chat API receives OpenAI-style `tools` schemas. The implementation dispatches streamed tool calls through `tools.py`; there is no OpenAPI specification or typed API server.

## Testing and Verification

There is currently no automated test suite and no test runner configuration. `pytest`, test discovery, mocks, or CI workflows are not present.

The repository can be checked for Python syntax from the repository root:

```bash
python3 -m compileall -q .
```

This is a syntax check, not a behavioral test.

For manual validation:

1. Start the assistant with valid chat and embedding credentials.
2. Confirm a general question receives a streamed answer.
3. Confirm `What time is it?` invokes `get_current_time`.
4. Confirm a weather question invokes `get_city_weather` with a city argument.
5. Confirm a Zorvex policy question invokes `search_knowledge_base`.
6. Confirm the returned answer cites a knowledge-base source.
7. Confirm `quit` exits cleanly.

## Current Implementation Status

### Implemented

- Terminal chat loop and conversation history.
- OpenAI-compatible chat and embeddings configuration.
- Streaming text and streamed tool-call reconstruction.
- Four tool definitions and dispatch.
- Five-step tool-loop safety limit.
- Argument and unknown-tool error handling.
- 500-character chunking and cosine-similarity retrieval.
- JSON vector-store cache.
- Zorvex-specific grounding instructions and source references.
- Debug logging behind `DEBUG=true`.

### Implemented with known limitations

- **Conversation history:** tool-call turns are appended, but the normal final assistant response is not appended after a no-tool-call step, so it may be missing from later conversation context.
- **Streaming interruption handling:** exception handling exists, but the final implementation contains a second pass over the same stream after the first pass.
- **Weather:** the tool uses `wttr.in` and has no API-key or structured-weather abstraction.
- **Fixed location:** `get_my_city` is a hard-coded project-specific value.
- **RAG cache:** the committed vector store is a static snapshot and is not rebuilt automatically when knowledge-base text changes.
- **Similarity quality:** retrieval is brute-force cosine similarity over a short JSON cache, with no index, threshold, reranking, or metadata filtering.
- **Token and answer limits:** the prompt asks for answers under 100 words, but no API `max_tokens` setting is configured.

### Not implemented

- Web or desktop UI.
- REST/GraphQL server.
- Persistent database or per-user sessions.
- Authentication or authorization.
- Formal configuration/dependency packaging.
- Automated unit, integration, or RAG evaluation tests.
- CI/CD workflows.
- Docker configuration.
- Observability beyond optional console debug logging.
- Incremental ingestion, document change detection, or vector-store reindexing.
- Security controls around live tool and weather integrations.

## Engineering Decisions

### OpenAI-compatible SDK

The project uses `OpenAI(base_url=..., api_key=...)` rather than coupling to one fixed hosted provider. This supports local or remote OpenAI-compatible chat and embeddings services.

### Tool calling instead of keyword routing

The model receives tool descriptions and chooses when to call them. The Python dispatcher is the final execution boundary, translating the model's function name and JSON arguments into local or HTTP actions.

### Cached JSON vector store

The committed cache avoids repeated embedding API calls and makes startup fast for the current knowledge base. The tradeoff is that cached embeddings can become stale or incompatible with a changed embedding model.

### Paragraph and fixed-size chunking

The RAG implementation first preserves paragraph boundaries and then divides each paragraph into 500-character slices. This is simple and deterministic, suitable for the small sample documents, but it does not perform overlap or semantic chunk boundaries.

### Cosine similarity

Cosine similarity ranks chunk embeddings because it measures direction rather than raw vector magnitude. NumPy makes the calculation compact, while the small JSON dataset makes this an understandable learning implementation.

### Evidence-dependent company answers

The system prompt requires Zorvex questions to use `search_knowledge_base` and only answer from retrieved text. This is a prompt-level grounding control, not a hard security boundary or a replacement for validated retrieval.

### Five-step agent limit

`MAX_STEPS = 5` prevents an unbounded tool-call loop. It is a safety constraint for the educational agent, not a general production planning or retry policy.

## Challenges and Lessons

Building the project exposed several practical gaps between a chat demo and an agent:

- Conversation state must preserve both assistant text and tool-call message structures.
- Streaming APIs may send tool names and arguments in fragments rather than complete objects.
- Tool arguments require parsing and validation before Python function dispatch.
- Exception handling must be attached to external API calls, streaming, HTTP requests, and JSON parsing.
- Embeddings are model-dependent; the cache must track the model that produced it.
- RAG quality depends on chunk size, query phrasing, retrieval limits, and prompt grounding.
- A system prompt improves behavior but cannot guarantee that the model follows every instruction.

## Future Roadmap

The following are proposals, not implemented features:

1. **Reliable agent loop**
   - Append all final assistant responses to history.
   - Simplify stream parsing and remove duplicate iteration.
   - Add typed tool-call state and stronger exception handling.

2. **Packaging and setup**
   - Add `.env.example`.
   - Add `requirements.txt` or `pyproject.toml`.
   - Add explicit Python-version guidance.

3. **RAG robustness**
   - Detect source-document changes and rebuild the cache automatically.
   - Store model/version metadata with the vector store.
   - Add overlapping chunks and configurable chunk size.
   - Introduce retrieval thresholds and reranking.

4. **Testing**
   - Unit-test tool dispatch and argument parsing.
   - Mock streaming responses and weather calls.
   - Test chunk creation and cosine ranking.
   - Add RAG answer-quality fixtures.

5. **Interfaces**
   - Move from a terminal loop to a local web UI or API.
   - Add persistent sessions and a vector database.
   - Add authentication if deployed for real users.

6. **Operations**
   - Add structured logging and metrics.
   - Add timeout and retry policies for external services.
   - Add CI and deployment configuration.

## Contributing

Contributions should preserve the project's purpose as a small, readable learning implementation. Useful contributions include focused bug fixes, tests, setup documentation, RAG improvements, and tool abstractions.

Because this repository contains no formal contribution guide or license, discuss substantial changes before publishing or relying on the project in a production setting.
