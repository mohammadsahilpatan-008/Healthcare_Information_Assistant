import os
import gradio as gr
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# ---------------- CONFIGURATION ----------------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

# ---------------- LOAD HEALTHCARE DOCUMENTS ----------------
loader = PyPDFDirectoryLoader("data")
documents = loader.load()
print("Total PDF pages loaded:", len(documents))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)
print("Total text chunks:", len(chunks))

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)
if vectorstore._collection.count() == 0:
    vectorstore.add_documents(chunks)
print("Total stored documents:", vectorstore._collection.count())

# ---------------- GEMINI AI ----------------
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3
)

prompt = ChatPromptTemplate.from_template("""
You are a Healthcare Information Assistant.
Answer only healthcare-related questions.
Use the following PDF context whenever relevant:
{context}
Question: {question}
Instructions:
1. First use information from the provided PDF context.
2. If the PDF does not contain enough information, use general healthcare knowledge.
3. Answer only healthcare-related questions.
4. Politely reject non-healthcare questions.
5. Give clear, simple and informative answers.
6. Do not provide medical diagnosis or prescribe medicines.
7. Recommend a qualified healthcare professional for serious health concerns.
""")
print("Gemini AI connected successfully!")

# ---------------- CHAT FUNCTION ----------------
def healthcare_chat(question, history):
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )
    relevant_docs = retriever.invoke(question)
    context = "\n\n".join(
        doc.page_content for doc in relevant_docs
    )
    chain = prompt | llm
    response = chain.invoke({
        "context": context,
        "question": question
    })
    return response.content

# ---------------- PROFESSIONAL UI DESIGN ----------------
custom_css = """
.gradio-container {
    max-width: 1450px !important;
    margin: auto !important;
    background: #f5f8fa !important;
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}
#main-header {
    background: linear-gradient(120deg, #073b3a, #087f72);
    border-radius: 18px;
    padding: 32px 35px;
    color: white;
    margin-bottom: 20px;
    box-shadow: 0 8px 25px rgba(7, 59, 58, 0.12);
}
#main-header h1 {
    color: white !important;
    font-size: 30px !important;
    font-weight: 750 !important;
    margin-bottom: 8px !important;
}
#main-header p {
    color: #d8f4ee !important;
    font-size: 15px !important;
}
#status-card {
    background: white;
    border: 1px solid #e2eceb;
    border-radius: 14px;
    padding: 17px;
    text-align: center;
    min-height: 85px;
}
#status-card h3 {
    color: #087f72;
    font-size: 19px;
    margin: 0;
}
#status-card p {
    color: #657575;
    font-size: 12px;
    margin: 5px 0 0;
}
#sidebar {
    background: white;
    border: 1px solid #e4eceb;
    border-radius: 16px;
    padding: 20px;
}
#sidebar h3 {
    color: #075e55;
}
#chat-panel {
    background: white;
    border: 1px solid #e4eceb;
    border-radius: 16px;
    padding: 16px;
}
#chat-title {
    color: #075e55;
    font-size: 21px;
    font-weight: 700;
}
#footer {
    text-align: center;
    color: #718080;
    font-size: 12px;
    padding: 18px;
    margin-top: 15px;
}
button.primary {
    background: #087f72 !important;
    border: none !important;
}
button.primary:hover {
    background: #06665c !important;
}
footer {
    display: none !important;
}
@media (max-width: 700px) {
    #main-header {
        padding: 22px 18px;
    }
    #main-header h1 {
        font-size: 23px !important;
    }
}
"""

# ---------------- CREATE APPLICATION ----------------
with gr.Blocks(
    title="Healthcare Information Assistant"
) as demo:
    gr.HTML("""
    <div id="main-header">
        <h1>✚ Healthcare Information Assistant</h1>
        <p>Your intelligent healthcare knowledge companion</p>
        <p>Explore health information, wellness guidance and first-aid knowledge.</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.HTML("""
            <div id="status-card">
                <h3>✚ AI HEALTHCARE</h3>
                <p>Intelligent Information Support</p>
            </div>
            """)
        with gr.Column(scale=1):
            gr.HTML("""
            <div id="status-card">
                <h3>PDF Knowledge</h3>
                <p>Document-based Answers</p>
            </div>
            """)
        with gr.Column(scale=1):
            gr.HTML("""
            <div id="status-card">
                <h3>24/7</h3>
                <p>Ask Questions Anytime</p>
            </div>
            """)

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=230):
            with gr.Group(elem_id="sidebar"):
                gr.Markdown("### ■ About Assistant")
                gr.Markdown(
                    "An AI-powered healthcare assistant "
                    "that provides educational health information "
                    "using a PDF knowledge base and Gemini AI."
                )
                gr.Markdown("---")
                gr.Markdown("### ■ Key Features")
                gr.Markdown("""
- Healthcare Question Answering
- PDF-Based Information Retrieval
- AI-Powered Responses
- Healthcare Topic Focus
- Simple Explanations
                """)
                gr.Markdown("---")
                gr.Markdown("### ■ Topics")
                gr.Markdown("""
- First Aid
- Healthy Lifestyle
- Common Health Conditions
- Mental Wellbeing
- Healthy Diet
                """)

        with gr.Column(scale=3, min_width=350):
            with gr.Group(elem_id="chat-panel"):
                gr.Markdown(
                    "### ■ Chat with your Healthcare Assistant",
                    elem_id="chat-title"
                )
                gr.Markdown(
                    "Ask a healthcare question below to get started."
                )
                gr.ChatInterface(
                    fn=healthcare_chat,
                    chatbot=gr.Chatbot(height=480),
                    textbox=gr.Textbox(
                        placeholder="Type your healthcare question here...",
                        lines=2,
                        max_lines=4
                    ),
                    examples=[
                        "What is a balanced diet?",
                        "What is first aid?",
                        "What are the causes of high blood pressure?",
                        "How can I maintain good mental health?",
                        "What are healthy lifestyle habits?"
                    ],
                    save_history=True
                )

    gr.HTML("""
    <div id="footer">
        ✚ Healthcare Information Assistant |
        Educational purposes only.
        This application does not replace professional medical advice.
    </div>
    """)

# ---------------- LAUNCH APPLICATION ----------------
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=True,
        theme=gr.themes.Soft(
            primary_hue="teal",
            secondary_hue="emerald",
            neutral_hue="slate"
        ),
        css=custom_css
    )