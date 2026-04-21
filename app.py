import os
import uuid
import tempfile

from flask import Flask, render_template, request, session, redirect, url_for, jsonify
from dotenv import load_dotenv
from werkzeug.utils import secure_filename

# LangChain
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Pinecone
from pinecone import Pinecone

# Local helpers
from src.prompt import get_prompt

# ── Environment ─────────────────────────────────────────────────────────────
load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

PINECONE_API_KEY    = os.environ["PINECONE_API_KEY"]
PINECONE_INDEX_NAME = os.environ["PINECONE_INDEX_NAME"]
GROQ_API_KEY        = os.environ["GROQ_API_KEY"]
FLASK_SECRET_KEY    = os.environ["FLASK_SECRET_KEY"]

# ── Flask ────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = FLASK_SECRET_KEY

# ── Shared singletons ────────────────────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

pc    = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0.4,
)

prompt = get_prompt()

# ── Helper ───────────────────────────────────────────────────────────────────

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def _build_rag_chain(namespace=None):
    search_kwargs = {"k": 4}
    if namespace:
        search_kwargs["namespace"] = namespace

    vector_store = PineconeVectorStore(
        index=index,
        embedding=embeddings,
        text_key="text",
    )
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs,
    )

    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# ── Session ──────────────────────────────────────────────────────────────────

@app.before_request
def init_session():
    if "namespace" not in session:
        session["namespace"] = str(uuid.uuid4())
    if "chat_history" not in session:
        session["chat_history"] = []
    if "has_upload" not in session:
        session["has_upload"] = False

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index_page():
    return render_template("chat.html", chat_history=session["chat_history"])


@app.route("/get", methods=["POST"])
def chat():
    user_msg = request.form.get("msg", "").strip()
    if not user_msg:
        return jsonify({"output": ["Please enter a message."]}), 400

    namespace = session["namespace"] if session["has_upload"] else None
    rag_chain = _build_rag_chain(namespace)

    try:
        answer = rag_chain.invoke(user_msg)
    except Exception as exc:
        print(f"[app] RAG chain error: {exc}")
        answer = "An internal error occurred. Please try again."

    history = session["chat_history"]
    history.append({"role": "user",  "content": user_msg})
    history.append({"role": "ai",    "content": answer})
    session["chat_history"] = history

    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    return jsonify({"output": lines or [answer]})


@app.route("/clear")
def clear():
    session["chat_history"] = []
    return redirect(url_for("index_page"))


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        if "file" not in request.files:
            return jsonify({"error": "No file part in request."}), 400

        file = request.files["file"]
        if not file or not file.filename:
            return jsonify({"error": "No file selected."}), 400

        if not file.filename.lower().endswith(".pdf"):
            return jsonify({"error": "Only PDF files are supported."}), 400

        filename = secure_filename(file.filename)
        namespace = session["namespace"]

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            file.save(tmp.name)
            loader    = PyPDFLoader(tmp.name)
            documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks   = splitter.split_documents(documents)

        vectors = []
        for i, chunk in enumerate(chunks):
            vec = embeddings.embed_query(chunk.page_content)
            vectors.append({
                "id":       f"{filename}-{i}",
                "values":   vec,
                "metadata": {"text": chunk.page_content},
            })

        batch_size = 100
        for start in range(0, len(vectors), batch_size):
            index.upsert(vectors[start : start + batch_size], namespace=namespace)

        session["has_upload"] = True
        return jsonify({
            "message": f"✅ '{filename}' uploaded — {len(chunks)} chunks stored."
        })

    return render_template("upload.html")


@app.route("/delete-upload")
def delete_upload():
    namespace = session.get("namespace")
    if namespace:
        try:
            index.delete(delete_all=True, namespace=namespace)
        except Exception as e:
            print(f"[app] Delete error: {e}")
    session["has_upload"] = False
    session["chat_history"] = []
    return jsonify({"message": "✅ Uploaded PDF deleted. Now using the default medical knowledge base."})


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
