from flask import Flask, render_template, jsonify, request
from src.helper import download_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import system_prompt
import os
import logging
import time


# -----------------------------
# LOGGING SETUP
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("chatbot.log"),
        logging.StreamHandler()
    ]
)

log = logging.getLogger(__name__)


# -----------------------------
# FLASK APP
# -----------------------------
app = Flask(__name__)


# -----------------------------
# LOAD ENV & INIT MODELS
# -----------------------------
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

log.info("Loading embeddings model...")
embeddings = download_embeddings()

index_name = "medical-index"

log.info("Connecting to Pinecone index...")
vectorstore = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

log.info("Initializing Chat Model...")
chat_model = ChatOpenAI(model="gpt-4o")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(chat_model, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)


# -----------------------------
# ROUTES
# -----------------------------
@app.route("/")
def index():
    log.info("Serving chat.html UI")
    return render_template("chat.html")


@app.route("/ask", methods=["POST"])
def ask():
    start = time.time()

    data = request.get_json()
    user_msg = data.get("question", "")

    log.info(f"User message received: {user_msg}")

    if not user_msg.strip():
        log.warning("Empty user message received")
        return jsonify({"answer": "Please type a message."})

    try:
        log.info("Running RAG Pipeline...")
        response = rag_chain.invoke({"input": user_msg})

        final_answer = response["answer"]
        log.info(f"Bot response: {final_answer}")

        log.info(f"Response time: {time.time() - start:.2f} sec")

        return jsonify({"answer": final_answer})

    except Exception as e:
        log.error(f"ERROR in /ask route: {str(e)}", exc_info=True)
        return jsonify({"answer": "Something went wrong on the server."})


# -----------------------------
# SERVER START
# -----------------------------
if __name__ == '__main__':
    log.info("Starting Flask server on port 8080...")
    app.run(host="0.0.0.0", port=8080, debug=True)
