"""Lab: Ask Brightline in LangChain. Documents, splitter, vector store, retriever, prompt, model.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/26/
Needs: CLAUDE_MODEL set, e.g. export CLAUDE_MODEL=claude-sonnet-5-5
"""
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic

# Step 1: documents with source metadata
corpus = {
    "travel-hotel": "Hotels: up to $250 per night in Tier 1 cities (New York, San Francisco, Chicago, Boston) and $175 elsewhere. Stays above the limit need a director's written approval before booking.",
    "travel-meals": "Meals on business travel are reimbursed up to $75 per day. Alcohol is not reimbursable. Submit receipts within 30 days.",
    "it-vpn": "To reset your VPN token, open the Brightline Access app, choose Reset token and confirm with your badge PIN. Error VPN-0x80 means the token expired.",
    "hr-pto": "Full-time employees accrue 1.5 days of paid time off per month. Up to 10 unused days carry over to the next year.",
}
docs = [Document(page_content=text, metadata={"source": src}) for src, text in corpus.items()]

# Step 2: split, keeping the source on every chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20, add_start_index=True)
chunks = splitter.split_documents(docs)

# Step 3: embed into an in-memory vector store
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = InMemoryVectorStore(embeddings)
vector_store.add_documents(chunks)

# Step 4: prompt, model and retriever
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using only the context below. Cite sources in brackets. "
               "If the answer is not there, say you don't know.\n\nContext:\n{context}"),
    ("human", "{question}"),
])
model = ChatAnthropic(model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"))   # don't set temperature on newer models
retriever = vector_store.as_retriever(search_kwargs={"k": 2})


# Step 5: answer, printing exactly what the model reads
def answer(question):
    found = retriever.invoke(question)
    context = "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in found)
    messages = prompt.invoke({"context": context, "question": question})
    print(messages.to_messages()[0].content)
    return model.invoke(messages).text


if __name__ == "__main__":
    print(len(docs), "documents")
    for c in chunks:
        print(c.metadata, c.page_content[:60])
    for doc, score in vector_store.similarity_search_with_score("What is the hotel limit in Boston?", k=2):
        print(round(score, 3), doc.metadata["source"], doc.page_content[:50])
    print(answer("What is the hotel limit in Boston?"))
    # Old tutorials import `from langchain.chains import RetrievalQA`. On langchain 1.x that
    # raises ModuleNotFoundError: legacy chains moved to the separate langchain-classic package.
