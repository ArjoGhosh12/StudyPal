# 📚 StudyPal — AI-Powered Class 12 Study Companion

**StudyPal** is an AI-powered educational chatbot designed to help Class 12 students learn, understand, and practice concepts from Biology, Physics, and Chemistry.

Built using **Retrieval-Augmented Generation (RAG)**, StudyPal retrieves relevant information from chapter-specific knowledge bases and uses a Large Language Model (LLM) to generate contextual, beginner-friendly explanations.

It also provides interactive quizzes and relevant YouTube video recommendations to create a more engaging learning experience.

---

## ✨ Features

### 1. Subject-Wise Learning
- Choose between Biology, Physics, and Chemistry.
- Explore individual chapters or study the entire subject.
- Access chapter-specific knowledge through vector databases.

### 2. AI-Powered Question Answering
- Ask questions about any selected chapter.
- Receive contextual answers using Retrieval-Augmented Generation.
- Beginner-friendly explanations with structured Markdown formatting.
- Mathematical equations rendered using LaTeX.
- Answers grounded in retrieved study material.

### 3. Interactive Quiz Generation
- Generate quizzes based on the selected chapter.
- Automatically generate exactly 5 multiple-choice questions.
- Each question contains four options (A, B, C, D).
- Covers different conceptual and numerical topics where relevant.
- Answers are initially hidden to encourage active learning.

### 4. Conversational Memory
- Maintains conversation history during a learning session.
- Uses LangChain's ConversationBufferMemory.
- Enables contextual follow-up questions.

### 5. YouTube Video Recommendations
- Searches for educational videos related to the student's current question.
- Provides up to 3 relevant video references.
- Generates search queries based on the selected subject and chapter.

### 6. Customizable User Interface
- Interactive Streamlit interface.
- Light mode and dark mode.
- Subject-specific color themes.
- Responsive layouts and interactive learning suggestions.

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM | Groq API |
| Language Model | openai/gpt-oss-120b |
| LLM Framework | LangChain |
| Vector Database | ChromaDB |
| Embedding Model | HuggingFace Sentence Transformers |
| Retrieval Strategy | Maximum Marginal Relevance (MMR) |
| Environment Management | Python Virtual Environment |
| Configuration | python-dotenv |
| Video Search | YouTube Video Search Utility |

---

## 🧠 System Architecture

StudyPal follows a Retrieval-Augmented Generation (RAG) architecture.

### How it works

1. **Document Preparation:** Educational materials are organized according to subjects and chapters.
2. **Text Processing:** Documents are processed and converted into smaller text chunks.
3. **Embedding Generation:** HuggingFace embedding models convert text chunks into numerical vector representations.
4. **Vector Storage:** Generated embeddings are stored in ChromaDB.
5. **User Query:** The student asks a question through the Streamlit interface.
6. **Semantic Retrieval:** ChromaDB retrieves relevant document chunks using similarity-based retrieval with MMR.
7. **Contextual Generation:** Retrieved content is passed to the Groq-powered LLM through LangChain.
8. **Response Generation:** The LLM generates a structured, context-aware response.
9. **Additional Resources:** Relevant YouTube educational videos are searched and displayed.

### Architecture Flow

```text
             Student
                |
                v
        Streamlit Interface
                |
                v
         Subject Selection
                |
                v
         Chapter Selection
                |
                v
          User Question
                |
                v
       LangChain Retrieval Chain
                |
                v
          ChromaDB Search
                |
                v
       Relevant Document Chunks
                |
                v
          Prompt Template
                |
                v
          Groq LLM API
                |
                v
       Contextual AI Response
                |
          +-----+------+
          |            |
          v            v
    Chat History   YouTube Search
          |            |
          v            v
       Student Learning Interface
```

---

## 📂 Project Structure

```text
Study-pal/
│
├── data/
│   └── class12/
│       ├── biology/
│       ├── physics/
│       └── chemistry/
│
├── chapters_vector_db/
│   ├── Alternating current/
│   ├── Current Electricity/
│   ├── Electric charges and fields/
│   ├── Electromagnetic Induction/
│   ├── Electromagnetic waves/
│   ├── Electrostatic potential and capacitance/
│   ├── Magnetism and matter/
│   └── Moving charges and magnetism/
│
├── vector_db/
│   ├── class_12_biology_vector_db/
│   ├── class_12_physics_vector_db/
│   └── class12_physics_vector_db/
│
├── src/
│   ├── main.py
│   ├── chatbot_utility.py
│   ├── get_yt_video.py
│   ├── vectorize_book.py
│   └── vectorize_script.py
│
├── .env
├── requirements.txt
└── README.md
```

*Note: The vector database directory names above reflect the current project structure and may be adjusted as the project evolves.*

---

## ⚙️ Installation and Setup

### Prerequisites

Make sure you have installed:

- Python 3.10 or later.
- pip package manager.
- Git.
- A Groq API key.

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
```

Navigate to the project directory:

```bash
cd Study-pal
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

Add:

```env
GROQ_API_KEY=your_groq_api_key
DEVICE=cpu
```

Replace the placeholder with your actual Groq API key.

Never commit your `.env` file or expose your API keys publicly.

### 5. Prepare Vector Databases

StudyPal uses ChromaDB to store and retrieve document embeddings.

Ensure that the required vector databases have been generated and are available in:

- `vector_db/` — subject-level vector databases.
- `chapters_vector_db/` — chapter-level vector databases.

The database directories must match the paths expected by the application.

If you are setting up the project from scratch, process your educational documents using the provided vectorization scripts:

- `vectorize_book.py`
- `vectorize_script.py`

Run these scripts according to their respective input and configuration requirements.

---

## ▶️ Running the Application

From the project root directory, execute:

```bash
streamlit run src/main.py
```

Streamlit will start the application and provide a local URL, usually:

```text
http://localhost:8501
```

Open the URL in your browser to start using StudyPal.

---

## 📖 How to Use StudyPal

1. Launch the application.
2. Select a subject: Biology, Physics, or Chemistry.
3. Select an individual chapter or choose All Chapters.
4. Ask questions related to your study material.
5. Explore AI-generated explanations.
6. Request a quiz to practice your understanding.
7. Explore relevant YouTube video recommendations.
8. Continue the conversation with contextual follow-up questions.

---

## 🔍 Retrieval Configuration

StudyPal uses Maximum Marginal Relevance (MMR) retrieval to retrieve relevant and diverse document chunks.

Current retrieval configuration:

```python
vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3}
)
```

The retriever returns 3 relevant document chunks to provide contextual information to the LLM.

The conversational retrieval chain combines:
- ChromaDB vector retrieval.
- HuggingFace embeddings.
- LangChain conversational memory.
- Groq-powered language generation.
- Custom educational prompt templates.

---

## 🔐 Security

- Store API credentials in environment variables.
- Keep `.env` excluded from version control.
- Never hardcode API keys in Python source files.
- Avoid uploading private credentials or sensitive configuration files to GitHub.

Recommended `.gitignore` entries:

```gitignore
.env
.venv/
__pycache__/
*.pyc
.pytest_cache/
```

---

## 🚀 Future Improvements

Potential enhancements for StudyPal include:

- [ ] Student authentication and personalized learning profiles.
- [ ] Persistent chat history across sessions.
- [ ] Interactive quiz evaluation and automatic scoring.
- [ ] Chapter-wise progress tracking.
- [ ] Difficulty-based question generation.
- [ ] Flashcard generation for revision.
- [ ] More detailed source citations in AI-generated answers.
- [ ] PDF upload functionality for personalized learning.
- [ ] Performance optimization for vector retrieval.
- [ ] Deployment with a cloud-hosted vector database.

---

## 👨‍💻 Author

**Arjo Ghosh**

Software Developer | AI & Machine Learning Enthusiast

---

## ⭐ Acknowledgements

StudyPal is built using open-source technologies and AI tools, including:

- [LangChain](https://www.langchain.com/)
- [Streamlit](https://streamlit.io/)
- [ChromaDB](https://www.trychroma.com/)
- [Hugging Face](https://huggingface.co/)
- [Groq](https://groq.com/)

---

**If you find StudyPal useful, consider giving this repository a ⭐ on GitHub!**

*Making learning smarter, one question at a time.* 📚