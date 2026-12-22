# Healthcare Information Assistant 🏥

An AI-powered Healthcare Information Assistant built using Python, Retrieval-Augmented Generation (RAG), and Google's Gemini AI.

## 📌 Project Overview

The Healthcare Information Assistant helps users obtain answers to general healthcare-related questions using information retrieved from a collection of healthcare PDF documents.

It uses AI and document retrieval techniques to provide relevant, context-based responses through an interactive chatbot.

## ✨ Features

- AI-powered healthcare question answering.
- Retrieval-Augmented Generation (RAG).
- PDF document processing and information extraction.
- Semantic search using vector embeddings.
- Context-based answers using Google Gemini.
- Interactive chatbot interface using Gradio.
- Filters unrelated questions to maintain healthcare-focused responses.
- Provides educational information rather than medical diagnosis.

## 🛠️ Technologies Used

- Python 3.12
- Google Gemini AI
- LangChain
- ChromaDB
- Hugging Face Embeddings
- Gradio
- PyPDF
- Python-dotenv

## 📂 Project Structure

```text
Healthcare_Information_Assistant/
│
├── app.py
├── requirements.txt
├── .gitignore
├── data/
│   └── Healthcare PDF Documents
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/mohammadsahilpatan-008/Healthcare_Information_Assistant.git
```

### 2. Navigate to the project directory

```bash
cd Healthcare_Information_Assistant
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the API key

Create a `.env` file in the project directory:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Never upload your API key to GitHub.

### 7. Run the application

```bash
python app.py
```

Open the Gradio interface displayed in your terminal.

## 🎯 Project Objective

To demonstrate how Artificial Intelligence, Natural Language Processing, and Retrieval-Augmented Generation can be used to build an interactive healthcare information assistant.

## ⚠️ Disclaimer

This application is intended for educational and general informational purposes only. It does not provide medical diagnosis or replace professional medical consultation.

## 👨‍💻 Developer

**Patan Mohammed Sahil**

B.Tech – Computer Science and Engineering

Geethanjali Institute of Science and Technology

## 📄 License

This project is developed for educational purposes.
