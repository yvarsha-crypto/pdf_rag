import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
#from langchain_openai import OpenAIEmbeddings -- no credits so alternative is used as huggingface embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma 
from dotenv import load_dotenv


load_dotenv()

def load_documents(docs_path):
    ''' Load docs from the specified path '''
    print(f"Loading documents from {docs_path}...")

    #checks if the path exists
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The specified path {docs_path} does not exist.")

    #load all the files from the directory
    loader = DirectoryLoader(
        path = docs_path,
        glob = "**/*.pdf",  # Load all .txt/.pdf files recursively
        loader_cls = PyPDFLoader,
        recursive = True
    )

    #loading the docs into a documents variable
    documents = loader.load()

    #check if the docs are present
    if not documents:
        raise ValueError(f"No documents found in the specified path {docs_path}.")

    for i, doc in enumerate(documents):
        print(f"\nDocument {i+1}:")
        print(f" Source: {doc.metadata['source']}")
        print(f" Content length: {len(doc.page_content)} characters")
        print(f" Content: {doc.page_content[:100]}...")  # Print first 100 characters
        print(f" Metadata: {doc.metadata}")

    return documents

#chunking the documents into smaller pieces
def chunk_documents(documents, chunk_size=1000, chunk_overlap=150):
    ''' Chunk the documents into smaller pieces '''
    print(f"\nChunking documents into pieces of size {chunk_size} with overlap {chunk_overlap}...")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:
        # printing the chunked documents
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n --- chunk {i+1} ---")
            print(f" Source: {chunk.metadata['source']}")
            print(f" Chunk length: {len(chunk.page_content)} characters")
            print(f" chunk content:")
            print(f" {chunk.page_content}")
            print(f"-" * 50)

        if len(chunks) > 5:
            print(f"\n...and {len(chunks) - 5} more chunks.")
    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """create a vector store from the chunked documents"""
    print(f"creating embeddings and storing them in {persist_directory}...")

    #embeddings
    embedding_model = HuggingFaceEmbeddings(model = "sentence-transformers/all-MiniLM-L6-v2")

    #creating chromadb vector store
    vector_store = Chroma.from_documents(
        documents = chunks,
        embedding = embedding_model,
        persist_directory = persist_directory,
        collection_metadata = {"hnsw:space": "cosine"}
    )
    print(f"--- finished creating vector store ---")

    print(f"vector store created and stored to {persist_directory}. You can now use this vector store for retrieval and question answering.")

    return vector_store 


def main():
    print("Starting the ingestion pipeline...")
    
    quantum_path = os.path.join(os.path.dirname(__file__),"directory_name")
    documents = load_documents(quantum_path)

    #chunk the documents into smaller pieces
    chunks = chunk_documents(documents)

    # embedding and storing the chunks in a vector store
    vector_store = create_vector_store(chunks)

if __name__ == "__main__":
    main()
