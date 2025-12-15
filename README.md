# Leapfrog Technology Q&A System
## AI-Powered Employee Knowledge Assistant | RAG + LangChain + Amazon Bedrock

### Problem Statement
Leapfrog Technology Inc., with 520 employees across 8 departments, needed an intelligent system to help employees quickly access company information about policies, benefits, projects, organizational structure, and HR procedures. Manual searching through multiple documents was inefficient. This RAG-based Q&A assistant provides instant, conversational answers to employee queries.

### Solution Overview
A production-ready RAG system that provides **natural, conversational answers** to employees about Leapfrog Technology's policies, benefits, projects, and organizational information.

- **RAG Architecture**: Retrieval-Augmented Generation for accurate, context-aware responses
- **Amazon Bedrock Nova Lite**: Advanced LLM for natural language generation
- **Titan Text Embeddings V2**: High-quality semantic search embeddings
- **LangChain 0.3.13**: LCEL-based orchestration and workflow management
- **ChromaDB 0.5.23**: Persistent vector store with automatic embedding management
- **PDO Prompts**: Conversational prompt engineering for human-like responses
- **Streamlit 1.40.0**: Beautiful, interactive web UI with company branding
- **Docker**: One-command deployment with multi-stage builds
- **10 Company Documents**: Pre-loaded with 186KB of realistic Leapfrog company data

### Project Structure
```
GenAI-final/
├── src/
│   ├── rag/
│   │   ├── embeddings.py       # Titan embeddings wrapper
│   │   ├── vectorstore.py      # ChromaDB integration
│   │   ├── retriever.py        # Document retrieval logic
│   │   └── chain.py            # RAG LCEL chain
│   ├── prompts/
│   │   └── pdo_templates.py    # PDO prompt templates
│   └── utils/
│       ├── document_loader.py  # PDF/DOCX/TXT/MD loaders
│       └── text_splitter.py    # Chunking strategies
├── data/
│   ├── documents/              # 10 Leapfrog company documents (186KB)
│   └── vectorstore/            # Persisted ChromaDB embeddings
├── docs/
│   ├── ARCHITECTURE.md         # System architecture
│   ├── COMPLETE_SYSTEM_DOCUMENTATION.md  # Detailed flow
│   ├── DOCKER_DEPLOYMENT.md    # Docker guide
│   └── STREAMLIT_UI_GUIDE.md   # UI usage guide
├── app.py                      # Streamlit web interface
├── main.py                     # CLI entry point
├── Dockerfile                  # Container definition
├── docker-compose.yml          # Docker orchestration
├── requirements.txt            # Python dependencies
├── .env.example                # Configuration template
└── README.md
```

### Technologies
- **LangChain 0.3.13**: LCEL-based RAG orchestration with modular components
- **Amazon Bedrock**: Nova Lite (generation) + Titan Embeddings V2 (1024 dimensions)
- **ChromaDB 0.5.23**: Persistent vector store with SQLite backend
- **Streamlit 1.40.0**: Interactive web UI with chat interface
- **Docker**: Multi-stage containerized deployment with Python 3.11-slim
- **NLTK**: Natural language processing for markdown document parsing
- **LangSmith**: Optional tracing and evaluation

### Key Features
1. **🚀 Leapfrog Technology Branding**: Custom UI with company icon and categories
2. **💬 Natural Conversational Responses**: Human-like answers without technical formatting
3. **📋 10 Information Categories**: 
   - Employee Onboarding & Welcome Process
   - Security & Compliance Policies (ISO 27001, GDPR)
   - Organization Structure & Leadership (520 employees, 8 departments)
   - Active Projects & Technology (23 ongoing projects)
   - Employee Benefits & Compensation
   - Leave & Attendance Policies
   - Code of Conduct & Ethics
   - Technical Development Standards
   - Employee Directory & Contacts
   - HR Policies & Procedures
4. **📚 Multi-Format Support**: PDF, DOCX, TXT, Markdown with NLTK processing
5. **🔍 Semantic Search**: Titan embeddings + ChromaDB vector store with persistence
6. **🤖 AI Generation**: Amazon Nova Lite with conversational PDO prompts
7. **📤 Dual Upload Methods**: UI file upload + directory ingestion
8. **🐳 Docker Ready**: One-command deployment with automatic dependency installation
9. **💾 Persistent Storage**: Vector store and chat history survive container restarts
10. **🎯 Pre-loaded Data**: 186KB of realistic company documents (7,176 lines)

---

## 🚀 Quick Start (Docker)

### Prerequisites
- Docker & Docker Compose installed
- AWS credentials with Bedrock access (us-east-1 region)
- Models enabled: `amazon.nova-lite-v1:0` and `amazon.titan-embed-text-v2:0`

### Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd GenAI-final
```

2. **Configure AWS credentials:**
```bash
cp .env.example .env
# Edit .env with your AWS credentials:
# AWS_ACCESS_KEY_ID=your_access_key
# AWS_SECRET_ACCESS_KEY=your_secret_key
# AWS_DEFAULT_REGION=us-east-1
```

3. **Launch the application:**
```bash
docker compose up -d
```

4. **Access the UI:**
Open your browser to **http://localhost:8501**

5. **Ingest company documents:**
- Click **"Ingest Directory Files"** in the sidebar
- Wait for "Successfully ingested 10 documents"
- Start asking questions!

### Example Queries
- "What are the employee benefits?"
- "How many annual leave days do employees get?"
- "What are the active projects?"
- "Who is the CTO of Leapfrog Technology?"
- "What is the security compliance policy?"
- "How does the onboarding process work?"

---

## 📋 Pre-loaded Company Documents

The system includes 10 realistic Leapfrog Technology Inc. documents:

| Document | Size | Lines | Format | Content |
|----------|------|-------|--------|---------|
| `employee_onboarding_guide.md` | 14 KB | 404 | Markdown | Welcome process, first-day activities, training schedule |
| `security_compliance_policy.txt` | 21 KB | 514 | Text | ISO 27001, GDPR, Nepal Data Protection Act compliance |
| `organization_hierarchy.md` | 9.2 KB | 290 | Markdown | CEO, CTO, 8 departments, leadership structure |
| `active_projects_portfolio.txt` | 26 KB | 791 | Text | 23 projects (FinTech, E-commerce, Healthcare, Enterprise) |
| `employee_benefits_package.md` | 13 KB | 378 | Markdown | Health insurance, PF, bonuses, allowances, perks |
| `leave_attendance_policy.txt` | 17 KB | 506 | Text | Annual, sick, casual, maternity, paternity leave policies |
| `code_of_conduct.md` | 18 KB | 549 | Markdown | Professional conduct, ethics, confidentiality, harassment prevention |
| `technical_development_standards.txt` | 24 KB | 788 | Text | Coding standards, Git workflow, testing, code review, security |
| `employee_directory_sample.md` | 16 KB | 518 | Markdown | Leadership team, department heads, contact information |
| `hr_policies_procedures.md` | 26 KB | 836 | Markdown | Recruitment, onboarding, performance, termination, grievances |

**Total:** 186 KB | 7,176 lines | Consistent company data (520 employees, 8 departments)

---

## 💻 Usage

### Streamlit UI (Recommended)

1. **Start the application:**
```bash
docker compose up -d
```

2. **Access the interface:**
Navigate to http://localhost:8501

3. **Ingest documents (first time):**
- Click **"📂 Ingest Directory Files"** in the sidebar
- Wait for confirmation message
- Documents are now searchable!

4. **Ask questions:**
- Type your question in the chat input
- Receive natural, conversational answers
- View chat history in the interface

5. **Upload additional documents:**
- Use the file uploader in the sidebar
- Click **"Process Files"**
- New documents added to the knowledge base

### CLI Mode (Optional)

```bash
# Enter the Docker container
docker exec -it rag-document-qa bash

# Run CLI queries
python main.py
```

---

## 🏗️ Architecture

### RAG Pipeline Flow
1. **Document Ingestion**: Load PDF/DOCX/TXT/MD files
2. **Text Splitting**: Chunk documents (512 tokens, 50 overlap)
3. **Embedding**: Generate Titan embeddings (1024 dimensions)
4. **Vector Store**: Persist in ChromaDB with SQLite backend
5. **Retrieval**: Semantic search (top-k=4 relevant chunks)
6. **Generation**: Nova Lite generates conversational answer with PDO prompts
7. **Response**: Natural language answer displayed in Streamlit UI

### Key Components
- **TitanEmbeddings**: Wrapper for `amazon.titan-embed-text-v2:0`
- **VectorStoreManager**: ChromaDB initialization and persistence
- **DocumentRetriever**: Similarity search with configurable k
- **RAGChain**: LCEL-based chain with conversational prompts
- **PDOPromptManager**: Natural conversation templates for Leapfrog context

---

## 🐳 Docker Deployment

### Build & Run
```bash
# Build and start
docker compose up -d --build

# View logs
docker compose logs -f

# Stop containers
docker compose down

# Rebuild after code changes
docker compose down && docker compose build && docker compose up -d
```

### Volumes
- `./data/documents:/app/data/documents` - Company documents
- `./data/vectorstore:/app/data/vectorstore` - Persistent embeddings

### Ports
- `8501:8501` - Streamlit web UI

---

## 📚 Documentation

- **[ARCHITECTURE.md](docs/ARCHITECTURE.md)** - System design and components
- **[COMPLETE_SYSTEM_DOCUMENTATION.md](docs/COMPLETE_SYSTEM_DOCUMENTATION.md)** - Detailed technical flow
- **[DOCKER_DEPLOYMENT.md](docs/DOCKER_DEPLOYMENT.md)** - Container setup guide
- **[STREAMLIT_UI_GUIDE.md](docs/STREAMLIT_UI_GUIDE.md)** - UI usage instructions

---

## 🛠️ Development

### Local Setup (Without Docker)

1. **Install Python 3.11+**

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download NLTK data:**
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger')"
```

5. **Configure environment:**
```bash
cp .env.example .env
# Edit .env with AWS credentials
```

6. **Run Streamlit:**
```bash
streamlit run app.py
```

### Project Dependencies
```
langchain==0.3.13
langchain-aws==0.2.10
langchain-community==0.3.13
chromadb==0.5.23
streamlit==1.40.0
pypdf==5.1.0
python-docx==1.1.2
python-dotenv==1.0.1
markdown==3.7
nltk==3.9.1
```

---

## 🔧 Configuration

### Environment Variables (.env)
```bash
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_DEFAULT_REGION=us-east-1

# Optional
LANGSMITH_API_KEY=your_langsmith_key
LANGCHAIN_TRACING_V2=true
```

### Model Configuration
- **LLM**: `amazon.nova-lite-v1:0` (fast, cost-effective)
- **Embeddings**: `amazon.titan-embed-text-v2:0` (1024 dimensions)
- **Temperature**: 0.7 (balanced creativity/consistency)
- **Max Tokens**: 2048
- **Chunk Size**: 512 tokens with 50 token overlap
- **Retrieval**: Top-k=4 most relevant chunks

---

## 🎯 Use Cases

### Employee Onboarding
- "What should I do on my first day?"
- "Where can I find the employee handbook?"

### HR Policies
- "How many sick leave days do I get?"
- "What is the performance review process?"

### Benefits & Compensation
- "What health insurance options are available?"
- "Do we get a provident fund?"

### Projects & Technology
- "What projects is the FinTech team working on?"
- "Which technologies does Leapfrog use?"

### Organizational Structure
- "Who is the head of the Engineering department?"
- "How many employees work at Leapfrog?"

### Security & Compliance
- "What are the data protection policies?"
- "Is the company ISO 27001 certified?"

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is for educational and demonstration purposes.

---

## 🙏 Acknowledgments

- **Leapfrog Technology Inc.** - Fictional company data for demonstration
- **Amazon Bedrock** - Nova Lite LLM and Titan Embeddings
- **LangChain** - RAG orchestration framework
- **ChromaDB** - Vector database
- **Streamlit** - Interactive UI framework

---

## 📞 Support

For questions or issues:
- Create an issue in the repository
- Check documentation in `/docs` folder
- Review Docker logs: `docker compose logs -f`

---

**Built with ❤️ using LangChain, Amazon Bedrock, and Streamlit**
8. **💾 Persistent Storage**: Vector store survives restarts