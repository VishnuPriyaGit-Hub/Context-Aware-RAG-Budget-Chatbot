# Context-Aware RAG Chatbot for Indian Union Budget (2023–2026)

This project implements a **Retrieval-Augmented Generation (RAG)** chatbot designed to answer questions about the **Indian Union Budget speeches (2023–2026)**.  
It combines a **FAISS vector database** for semantic search with a **history-aware retriever** to handle conversational context, ensuring accurate and contextually relevant answers.

---

## 🚀 Features
- **Context-aware query rewriting**: Reformulates follow-up questions into standalone queries before retrieval.
- **FAISS vector store**: Efficient semantic search over budget speech embeddings.
- **Custom QA prompt**: Ensures answers are strictly based on retrieved budget excerpts.
- **Conversation memory**: Maintains chat history for multi-turn interactions.
- **Fallback handling**: Responds with *“I’m not sure based on the available budget speech documents”* if the answer isn’t found in context.

---
## Project Structure:
├── chatbot.py        # Main chatbot script
├── FinancialBills_faiss_index/  # FAISS vector DB
├── requirements.txt         # Python dependencies
└── ingest.py               # embed and load the Vector DB with Docuement in Documents folder
└── README.md               # has 4 files for Budget Speech
├── .env    # Environment variables
└── README.md                # Project documentation

## Instructions :

- ** MAke sure the Nessary documents are placed under Document Folder.
- ** Run the Python Script ingest.py this will Chunk and load the Documents into the Vector DB Batch wise.
- ** post this the Vector DB will be updated with Index.
- ** Run the Python Script Chatbot.py. This will ask for user Query.
- ** Give Exit to close the Chat Bot.
