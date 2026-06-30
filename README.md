# Animus

### Animal Intelligence System
*A domain-specific RAG-based AI system that acts as an ethologist using curated behavioral data to generate structured response.*

---

## 👥 Contributors
- **AsherWood39**
- **Maria Rose Biju**
- **KSManuraj**

---

## 📝 Abstract
Ethology is the scientific study of animal behavior and how animals interact with their environment. This project builds a RAG-based AI system that acts as an ethologist using curated behavioral data to generate structured responses. It explains animal behavior through ecological, evolutionary, and observational perspectives rather than simple facts. The expected outcome is a domain-specific assistant that provides research-style insights for education and understanding.

---

## ⚙️ Workflow Pipeline
Animus retrieves live context from the **Animal Diversity Web (ADW)** to synthesize its answers. Below is the workflow pipeline diagram showing how a user query travels through validation, retrieval, and generation:

```mermaid
graph TD
    User([User Input]) -->|Animal & Question| FE[Flask Frontend]
    FE -->|POST /chat| BE[FastAPI Backend]
    BE -->|Input Check| G[Input Guardrails]
    G -->|Check safe/role-play| SC[Intent Classifier]
    SC -->|DENY| Err[Deny Message]
    SC -->|ALLOW / PARTIAL| Fetch[Scrape ADW via BeautifulSoup]
    Fetch -->|Raw HTML| Parsed[Extract Content & Scientific Name]
    Parsed -->|Text Chunks| Split[RecursiveCharacterTextSplitter]
    Split -->|Embeddings| FAISS[FAISS Vector Store in RAM]
    FAISS -->|Retrieve Top K=4| RAG[RAG Prompt Assembly]
    RAG -->|Enriched Prompt| Groq[Groq LLM Llama 3.3]
    Groq -->|Raw Answer| Val[Output Validator]
    Val -->|Validate Schema & Guardrails| Resp[Return Structured Markdown Response]
    Resp --> FE
```

### Process Description:
1. **Input Submission:** The user inputs an animal name (e.g., *Panthera leo*) and a behavior-based question on the frontend.
2. **Proxy Request:** The Flask frontend proxies the request to the FastAPI backend.
3. **Input Guardrails & Intent Classification:** The backend runs a regex matcher and an LLM intent classifier to block jailbreaks, prompt injection, and unrelated queries.
4. **Live Data Fetching:** The backend performs a live search on ADW, resolving the species scientific name and fetching the full behavioral account.
5. **Text Chunking:** LangChain's `RecursiveCharacterTextSplitter` breaks down the text in RAM.
6. **Vectorization & Retrieval:** HuggingFace `all-MiniLM-L6-v2` embeds the text chunks, storing them in an in-memory `FAISS` vector database. The top 4 most relevant chunks are retrieved.
7. **RAG Inference:** The retrieved context is combined with the original query in a highly defined system prompt and processed by Groq using `llama-3.3-70b-versatile`.
8. **Output Validation:** The generated output is validated to ensure required sections (`Summary`, `Expert Note`, and `Source`) are present and no internal prompt details have leaked.
9. **Display:** The structured markdown is parsed and rendered in the frontend interface.

---

## 📂 Folder Structure
The repository is split into frontend and backend components:

```text
Animus/
├── backend/
│   ├── routes/
│   │   ├── chat.py             # Chat endpoint route definitions
│   │   └── health.py           # API health status check route
│   ├── schemas/
│   │   └── chat.py             # Pydantic data schemas
│   ├── services/
│   │   └── ai.py               # Core RAG, scraping, FAISS, and LangChain logic
│   ├── config.py               # Environment configuration settings
│   ├── Dockerfile              # Dockerfile for backend service
│   ├── main.py                 # FastAPI application root configuration
│   └── requirements.txt        # Backend dependencies
├── frontend/
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css       # Custom stylesheets
│   │   └── js/
│   │       └── script.js       # Client-side UI scripts and custom Markdown parser
│   ├── templates/
│   │   ├── base.html           # Shared layout template
│   │   └── index.html          # Main chat application page template
│   ├── app.py                  # Flask application entry point
│   ├── Dockerfile              # Dockerfile for frontend service
│   └── requirements.txt        # Frontend dependencies
├── .gitignore                  # Git ignored files and directories
└── README.md                   # Project documentation (this file)
```

---

## 🛠️ Technologies Used
- **Frontend:**
  - [Flask](https://flask.palletsprojects.com/) (Web framework & proxy)
  - HTML5 & CSS3 (Glassmorphism & modern UI/UX design)
  - Vanilla JavaScript (Fetch API, dynamic DOM updates, custom markdown parser)
- **Backend:**
  - [FastAPI](https://fastapi.tiangolo.com/) (High-performance web API framework)
  - [Uvicorn](https://www.uvicorn.org/) (ASGI server)
  - [Pydantic](https://docs.pydantic.dev/) (Data validation)
- **AI / RAG Infrastructure:**
  - [LangChain](https://www.langchain.com/) (Chaining LLMs and document retrieval components)
  - [FAISS](https://github.com/facebookresearch/faiss) (High-efficiency in-memory vector database)
  - [HuggingFace Embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`all-MiniLM-L6-v2` for local vector representation)
  - [Groq API](https://groq.com/) (Running the `llama-3.3-70b-versatile` LLM)
- **Web Scraping:**
  - [BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/) (HTML parser)
  - [Requests](https://requests.readthedocs.io/) (HTTP client library)

---

## 🚀 Setup & Execution Guide

### Prerequisites
- Python 3.10 or 3.11 installed.
- A **Groq API Key** (Get one at [console.groq.com](https://console.groq.com/)).

### Step 1: Clone the Repository
```bash
git clone https://github.com/AsherWood39/Animus.git
cd Animus
```

### Step 2: Configure the Backend Environment
Create a `.env` file inside the `backend/` directory:
```bash
# On Windows PowerShell
New-Item -Path "backend\.env" -ItemType "File"
Add-Content -Path "backend\.env" -Value 'GROQ_API_KEY="your_groq_api_key_here"'
```
Alternatively, open `backend/.env` in an editor and write:
```env
GROQ_API_KEY="your_groq_api_key_here"
```

### Step 3: Run the Backend Service
Open a terminal in the root folder, navigate to `backend/`, install requirements, and start Uvicorn:
```bash
cd backend
python -m venv .venv
# Activate environment:
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
The backend API documentation will be available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Step 4: Run the Frontend Service
Open a **new** terminal in the root folder, navigate to `frontend/`, install requirements, and start Flask:
```bash
cd frontend
python -m venv .venv
# Activate environment:
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```
The application will launch on [http://127.0.0.1:5000](http://127.0.0.1:5000).

---

## 🐳 Running with Docker
If you have Docker installed, you can build and run both services:

### 1. Build and Run Backend
```bash
cd backend
docker build -t animus-backend .
docker run -d -p 8000:8080 --env GROQ_API_KEY="your_groq_api_key_here" animus-backend
```

### 2. Build and Run Frontend
```bash
cd ../frontend
docker build -t animus-frontend .
docker run -d -p 5000:5000 --env BACKEND_URL="http://host.docker.internal:8000" animus-frontend
```

---

## 🖼️ Bot Screenshots
<img width="1907" height="1078" alt="Screenshot 2026-06-30 083702" src="https://github.com/user-attachments/assets/60ed295a-af43-4896-bb34-c213b713873e" />
<img width="1907" height="1077" alt="Screenshot 2026-06-30 083719" src="https://github.com/user-attachments/assets/70789508-ecae-4570-b822-d8562b4566f1" />
<img width="1905" height="1078" alt="Screenshot 2026-06-30 083730" src="https://github.com/user-attachments/assets/7957358d-d4ab-487e-b700-c650d6d6564c" />

### 1. Main Dashboard / Chat Interface
<!-- ![Animus Chat Page](path/to/screenshot1.png) -->
*(Insert main interface screenshot)*

### 2. Sample RAG Output / Analysis
<!-- ![Animus Response Sample](path/to/screenshot2.png) -->
*(Insert response/answer screenshot)*

---

## 📚 External Resources
- [Animal Diversity Web (ADW)](https://animaldiversity.org/) - Database used for retrieving scientific animal biology and ethology context.
