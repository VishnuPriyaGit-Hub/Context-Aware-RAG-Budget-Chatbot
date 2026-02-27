import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# -----------------------------------------
# ENV
# -----------------------------------------
load_dotenv()

DATA_FOLDER = "documents"
VECTOR_DB_PATH = "FinancialBills_faiss_index"

# -----------------------------------------
# LOAD PDFs
# -----------------------------------------
documents = []

for file in os.listdir(DATA_FOLDER):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(DATA_FOLDER, file))
        documents.extend(loader.load())

print(f"Loaded {len(documents)} pages from PDFs")
# -----------------------------------------
# SPLIT TEXT (TOKEN SAFE)
# -----------------------------------------

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    model_name="text-embedding-3-small",
    chunk_size=800,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} token-safe text chunks")

safe_chunks = [c for c in chunks if c.page_content.strip()]
print(f"Using {len(safe_chunks)} clean chunks")

# -----------------------------------------
# EMBEDDINGS
# -----------------------------------------

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_API_BASE")
)

# -----------------------------------------
# STORE IN VECTOR DB (SAFE BATCHING)
# -----------------------------------------

BATCH_SIZE = 10

vectorstore = None

for i in range(0, len(safe_chunks), BATCH_SIZE):
    batch = safe_chunks[i:i+BATCH_SIZE]
    texts = [doc.page_content for doc in batch]
    metadatas = [doc.metadata for doc in batch]

    if vectorstore is None:
        vectorstore = FAISS.from_texts(
            texts,
            embeddings,
            metadatas=metadatas
        )
    else:
        vectorstore.add_texts(
            texts,
            metadatas=metadatas
        )

print("Vector DB created successfully")
vectorstore.save_local(VECTOR_DB_PATH)
print(f"Financial bill knowledge base successfully indexed")
