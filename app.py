from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS
import chromadb
import os
from ingest import split_into_chunks
from pypdf import PdfReader
import time 

#One-Time setup - runs once when app.ppy starts

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("papers")
model = SentenceTransformer('all-MiniLM-L6-v2')
load_dotenv(".env.local")
api_key = os.getenv("GROQ_API_KEY")
client_groq = Groq(api_key = api_key)
os.makedirs("uploads", exist_ok=True)

def ingest_pdf(file_path, file_name):
    """
    Ingest a PDF file, extract text, split into chunks, generate embeddings, and store in ChromaDB.

    Parameters:
        file_path (str): Path to the PDF file to be ingested.
    """
    # generat time of the upload
    upload_id = str(int(time.time()))  # Unique ID based on current timestamp

    # Load the PDF
    reader = PdfReader(file_path)

    # Extract text from all pages
    text = ""
    for page in reader.pages:
        text += page.extract_text() + " "

    chunks = split_into_chunks(text)
    embeddings = model.encode(chunks)

    ids = [f"{file_name}-{upload_id}-chunk-{i}" for i in range(len(chunks))] 
    documents = chunks
    metadatas = [{"source": os.path.basename(file_path)} for _ in chunks] 
    embeddings_list = embeddings.tolist() 
    collection.add(ids=ids, documents=documents, embeddings=embeddings_list, metadatas=metadatas)

def giving_context(query, source = None):

    query_embedding = model.encode(query).tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results = 3, where = {"source": source} if source else None)
    retrieved_chunks = results['documents'][0]
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""Answer the question using ONLY the context below. If the answer isn't in the context, say so.

    Context:
    {context}

    Question: {query}

    Answer:"""

    response = client_groq.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}]
    )

    return (response.choices[0].message.content)


app = Flask(__name__)
CORS(app)

@app.route("/upload", methods = ["POST"])
def upload_route():
    file = request.files.get('pdf')
    if file:
        file_path = os.path.join("uploads", file.filename)
        file.save(file_path)
        ingest_pdf(file_path, file.filename)
        return jsonify({"message": "File ingested successfully."})
    else:
        return jsonify({"error": "No file provided."}), 400

@app.route("/ask", methods = ["POST"])
def ask_route(): 
    data = request.get_json() 
    query = data.get("query") 
    source = data.get("source")
    answer = giving_context(query, source)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(debug = True)