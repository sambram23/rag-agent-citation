# RAG Agent with Citation Grounding

An AI-powered **Retrieval-Augmented Generation (RAG) Agent** designed to provide reliable and context-aware responses by grounding Large Language Model (LLM) outputs in external knowledge sources and providing relevant citations.

## 🚀 Phase 1 — Project Setup & LLM Integration

### ✅ Completed

Phase 1 focuses on establishing the foundation of the RAG Agent and integrating the Large Language Model.

The following components have been implemented:

* Created and initialized the GitHub repository.
* Set up the initial Python project structure.
* Created a Python virtual environment.
* Added project dependencies using `requirements.txt`.
* Configured environment variables using `.env`.
* Created `.env.example` for safe environment configuration.
* Configured `.gitignore` to prevent sensitive and unnecessary files from being committed.
* Integrated the **Google Gemini API**.
* Configured the Gemini API key through environment variables.
* Established communication between the Python application and Gemini.
* Tested basic prompt-based interaction with the Gemini model.
* Handled Gemini model/API availability issues encountered during development.
* Prepared the project foundation for the upcoming RAG pipeline.

---

## 🛠️ Technologies Used

| Technology                     | Purpose                          |
| ------------------------------ | -------------------------------- |
| **Python**                     | Core programming language        |
| **Google Gemini API**          | Large Language Model integration |
| **Git**                        | Version control                  |
| **GitHub**                     | Source code repository           |
| **Python Virtual Environment** | Dependency isolation             |
| **python-dotenv**              | Environment variable management  |

---

## 📁 Project Structure

```text
rag-agent-citation/
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
│
└── ...
```

---

## 🔐 Environment Configuration

The Gemini API key is stored using environment variables rather than being directly written into the source code.

Create a `.env` file in the root directory:

```env
GEMINI_API_KEY=your_api_key_here
```

The repository also contains an `.env.example` file:

```env
GEMINI_API_KEY=
```

The `.env.example` file allows other developers to understand which environment variables are required without exposing the actual API key.

> **Important:** Never commit your `.env` file or API keys to GitHub.

---

## 🚫 Git Ignore & Security

The project uses `.gitignore` to prevent sensitive files and unnecessary generated files from being tracked.

Important entries include:

```gitignore
.env
.env.*
!.env.example

__pycache__/
*.py[cod]

.venv/
venv/

data/*
!data/.gitkeep

*.log
*.db
*.sqlite
*.sqlite3

.vscode/
```

This ensures that sensitive credentials and local development files remain outside the public repository.

---

## 🤖 Gemini LLM Integration

Google Gemini is used as the initial LLM backend for the project.

The basic integration workflow is:

```text
Python Application
       │
       ▼
Environment Configuration
       │
       ▼
Gemini API
       │
       ▼
Gemini LLM
       │
       ▼
Generated Response
```

The Gemini API key is loaded from the environment rather than being hard-coded.

---

## 🔄 Phase 1 Workflow

```text
Create Project
      │
      ▼
Set Up Python Environment
      │
      ▼
Install Dependencies
      │
      ▼
Configure .env
      │
      ▼
Configure .gitignore
      │
      ▼
Integrate Gemini API
      │
      ▼
Connect to Gemini LLM
      │
      ▼
Test Prompt & Response
      │
      ▼
Phase 1 Completed ✅
```

---

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/sambram23/rag-agent-citation.git
```

Navigate into the project:

```bash
cd rag-agent-citation
```

### 2. Create a Virtual Environment

#### Windows

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API Key

Create a `.env` file:

```env
GEMINI_API_KEY=your_api_key_here
```

Replace `your_api_key_here` with your Gemini API key.

### 5. Run the Application

Run the Phase 1 Gemini integration script:

```bash
python <your_script>.py
```

---

## 🧪 Phase 1 Testing

The initial implementation verifies that:

* The environment variables are loaded correctly.
* The Gemini API key is accessible.
* The application can communicate with the Gemini API.
* A prompt can be sent to the Gemini model.
* The Gemini model returns a generated response.

Basic workflow:

```text
User Prompt
     ↓
Python Application
     ↓
Gemini API
     ↓
Gemini Model
     ↓
Generated Response
```

---

## 📊 Project Progress

| Phase       | Description                            | Status      |
| ----------- | -------------------------------------- | ----------- |
| **Phase 1** | Project Setup & Gemini LLM Integration | ✅ Completed |
| **Phase 2** | Document Ingestion & Processing        | 🔜 Planned  |
| **Phase 3** | Embeddings & Vector Database           | 🔜 Planned  |
| **Phase 4** | Document Retrieval                     | 🔜 Planned  |
| **Phase 5** | Citation Grounding                     | 🔜 Planned  |
| **Phase 6** | Complete RAG Agent                     | 🔜 Planned  |
| **Phase 7** | Evaluation & Optimization              | 🔜 Planned  |
| **Phase 8** | Deployment                             | 🔜 Planned  |

---

## 🔮 Future Implementations

### Phase 2 — Document Ingestion

* Support PDF and text documents.
* Extract text from uploaded documents.
* Clean and preprocess extracted text.
* Split documents into meaningful chunks.
* Store document metadata.

### Phase 3 — Embeddings & Vector Database

* Generate embeddings for document chunks.
* Select and integrate a vector database.
* Store document embeddings.
* Implement similarity-based search.

### Phase 4 — Retrieval Pipeline

* Convert user queries into embeddings.
* Retrieve the most relevant document chunks.
* Implement Top-K retrieval.
* Improve retrieval relevance.
* Experiment with reranking techniques.

### Phase 5 — Citation Grounding

* Associate retrieved chunks with their original sources.
* Track document names and metadata.
* Generate citations for model responses.
* Ensure answers are grounded in retrieved content.
* Reduce unsupported responses.

### Phase 6 — RAG Agent

Build the complete pipeline:

```text
User Query
    ↓
Query Processing
    ↓
Retriever
    ↓
Relevant Documents
    ↓
Context Construction
    ↓
Gemini LLM
    ↓
Grounded Response
    ↓
Source Citations
```

### Phase 7 — Evaluation & Optimization

Evaluate the system based on:

* Retrieval relevance
* Answer accuracy
* Context relevance
* Citation correctness
* Citation completeness
* Response faithfulness
* Latency

### Phase 8 — Deployment

Potential deployment features include:

* Web-based user interface
* API endpoint
* Document upload interface
* Conversational RAG interface
* Cloud deployment
* Production configuration

---

## 🎯 Final Goal

The final system will evolve from the current Gemini-based foundation into a complete **citation-grounded RAG Agent** capable of:

```text
Documents
    ↓
Document Processing
    ↓
Chunking
    ↓
Embeddings
    ↓
Vector Database
    ↓
Retrieval
    ↓
Relevant Context
    ↓
Gemini LLM
    ↓
Grounded Answer
    ↓
Citations
```

The primary objective is to build a system where generated answers can be traced back to the source information used to produce them.

---

## 👨‍💻 Author

### Sambram A

**B.E. Electronics & Communication Engineering**

* GitHub: [github.com/sambram23](https://github.com/sambram23)
* LinkedIn: [linkedin.com/in/sambram-a-23848224](https://linkedin.com/in/sambram-a-23848224)

---

## 📌 Current Status

**Phase 1 — Completed ✅**

The project foundation, environment configuration, GitHub repository, security configuration, and Gemini LLM integration have been successfully implemented.

**Next:** Document ingestion → Embeddings → Vector Database → Retrieval → Citation Grounding → Complete RAG Agent.
