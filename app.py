# Install Required Packages
!pip install -q \
gradio \
faiss-cpu \
pypdf \
sentence-transformers \
langchain \
langchain-community \
langchain-google-genai \
google-generativeai \
langchain-text-splitters

# ================================
# Import Libraries
# ================================

import os
import gradio as gr

from google.colab import files
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI


# ================================
# Step 1: Upload PDF
# ================================

print("Please upload your PDF file")

uploaded = files.upload()

pdf_path = list(uploaded.keys())[0]
print(f"Uploaded File: {pdf_path}")


# ================================
# Step 2: Read PDF Content
# ================================

reader = PdfReader(pdf_path)

raw_text = ""

for page in reader.pages:
    text = page.extract_text()
    if text:
        raw_text += text

print("PDF Loaded Successfully")
print(raw_text[:2000])


# ================================
# Step 3: Split Text into Chunks
# ================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

documents = text_splitter.create_documents([raw_text])

print(f"Total Chunks Created: {len(documents)}")


# ================================
# Step 4: Load Embedding Model
# ================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embeddings Model Loaded Successfully")


# ================================
# Step 5: Create FAISS Vector DB
# ================================

vectorstore = FAISS.from_documents(
    documents,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

print("FAISS Vector DB Created Successfully")


# ================================
# Step 6: Set Gemini API Key
# ================================

# Replace with your own Gemini API Key
os.environ["GOOGLE_API_KEY"] = "YOUR_GOOGLE_API_KEY"


# ================================
# Step 7: Load Gemini Model
# ================================

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0
)

print("Gemini Connected Successfully")


# ================================
# Step 8: Ask Question Function
# ================================

def ask_question(question):
    try:
        # Retrieve relevant chunks
        docs = retriever.invoke(question)

        if not docs:
            return "No relevant information found in the uploaded PDF."

        context = "\n\n".join([
            doc.page_content for doc in docs
        ])

        prompt = f"""
You are an intelligent PDF assistant.

Answer the user's question ONLY using the provided context.

If the answer is not present in the context, say:
"I could not find this information in the uploaded document."

Context:
{context}

Question:
{question}

Answer:
"""

        response = llm.invoke(prompt)

        return response.content

    except Exception as e:
        return f"Error: {str(e)}"


# ================================
# Step 9: Gradio Chatbot UI
# ================================

def chatbot_interface(message, history):
    response = ask_question(message)
    return response


demo = gr.ChatInterface(
    fn=chatbot_interface,
    title="RAG PDF Chatbot",
    description="Upload PDF → Ask Questions → Chat with Your Document",
    textbox=gr.Textbox(
        placeholder="Ask anything from your uploaded PDF...",
        container=True,
        scale=7
    ),
    theme="soft"
)


# ================================
# Step 10: Launch App
# ================================

demo.launch(share=True)