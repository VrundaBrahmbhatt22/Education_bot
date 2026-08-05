# 🎓 StudyMate AI – Grounded Educational RAG Assistant

StudyMate AI is a document-grounded educational chatbot and AI study assistant. Built with **Streamlit**, **Groq API** (`llama-3.3-70b-versatile`), and **ChromaDB**, it allows students and educators to upload PDF study materials and interactively generate grounded Q&A responses, summaries, quizzes, and structured study notes.

---

## ✨ Features

- 💬 **Document-Grounded Q&A (RAG):** Ask questions about uploaded PDFs and receive answers backed by exact source text and page citations.
- 📝 **Automated Summaries:** Generate concise, standard, or detailed summaries grounded directly in study materials.
- 🧪 **Interactive Quiz Generator:** Automatically create custom quizzes with selectable question types (*Multiple Choice*, *True/False*, *Short Answer*, *Mixed*), difficulty levels (*Easy*, *Medium*, *Hard*), and question counts (3–10).
- 📑 **Structured Study Notes:** Create revision sheets, key concept overviews, and Q&A flashcard content tailored for exam prep.
- 🎯 **AI Agent Request Routing:** Powered by Groq LLM to automatically parse user prompts and route to the appropriate tool workflow.

---

## 🛠️ Tech Stack

- **Frontend / UI:** [Streamlit](https://streamlit.io/)
- **LLM Provider:** [Groq API](https://groq.com/) (`llama-3.3-70b-versatile`)
- **Vector Store:** [ChromaDB](https://www.trychroma.com/)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **PDF Processing:** `pypdf`
- **Language & Runtime:** Python 3.10+

---

## 📁 Project Structure

```text
Education_chatbot/
├── app/
│   ├── main.py              # Streamlit application entry point & UI
│   └── simple_app.py        # Lightweight UI fallback
├── src/
│   ├── agent.py             # Groq-powered AI request router & intent classifier
│   ├── rag_pipeline.py      # RAG pipeline for grounded question answering
│   ├── study_tools.py       # Quiz, summary, and study notes generation logic
│   ├── vector_store.py      # ChromaDB integration and semantic search
│   ├── document_processor.py# PDF text extraction & page parsing
│   ├── text_chunker.py      # Document chunking logic with metadata tracking
│   └── llm_client.py        # Groq API client integration wrapper
├── data/
│   └── chroma_db/           # Local Chroma vector database storage
├── .env                     # Local environment variables (API keys)
├── .gitignore               # Git ignore rules
├── requirements.txt         # Python project dependencies
└── README.md                # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/Education_chatbot.git
cd Education_chatbot
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Launch the Application
```bash
streamlit run app/main.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser to start studying!

---

## 📄 License
This project is open-source under the MIT License.
