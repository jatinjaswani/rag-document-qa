import os
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

def load_and_split_document(file_path: str, chunk_size: int = 400, chunk_overlap: int = 50):
    """Load a PDF document and split it into overlapping chunks."""
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    
    chunks = splitter.split_documents(documents)
    print(f"Document split into {len(chunks)} chunks")
    return chunks

def build_vector_store(chunks):
    """Generate embeddings and build FAISS vector index."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vector_store = FAISS.from_documents(chunks, embeddings)
    print("Vector store built successfully")
    return vector_store

def retrieve_context(vector_store, query: str, top_k: int = 4):
    """Retrieve top-k most semantically relevant chunks for a query."""
    results = vector_store.similarity_search(query, k=top_k)
    context = "\n\n".join([doc.page_content for doc in results])
    return context

def generate_answer(query: str, context: str) -> str:
    """Generate a grounded answer using Anthropic Claude API."""
    import anthropic
    
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    
    prompt = f"""You are a helpful assistant. Answer the question based ONLY on the context provided below.
If the answer is not in the context, say "I don't have enough information to answer this."

Context:
{context}

Question: {query}

Answer:"""
    
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response.content[0].text

def run_rag_pipeline(file_path: str, query: str):
    """Run the complete RAG pipeline end to end."""
    print(f"\nQuery: {query}\n")
    
    # Step 1: Load and chunk the document
    chunks = load_and_split_document(file_path)
    
    # Step 2: Build vector store
    vector_store = build_vector_store(chunks)
    
    # Step 3: Retrieve relevant context
    context = retrieve_context(vector_store, query)
    print(f"Retrieved {len(context)} characters of context")
    
    # Step 4: Generate grounded answer
    answer = generate_answer(query, context)
    print(f"\nAnswer: {answer}")
    return answer

if __name__ == "__main__":
    # Example usage - replace with your PDF path and question
    run_rag_pipeline(
        file_path="sample.pdf",
        query="What is the main topic of this document?"
    )