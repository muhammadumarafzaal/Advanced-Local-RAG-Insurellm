import shutil
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv(override=True)

DB_NAME = Path(__file__).parent.parent / "vector_db"
KNOWLEDGE_BASE = Path(__file__).parent.parent / "knowledge-base"

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

def fetch_documents():
    if not KNOWLEDGE_BASE.exists():
        print(f"❌ Knowledge base not found at {KNOWLEDGE_BASE}")
        print("💡 Create the folder and add .md files")
        return []
    
    loader = DirectoryLoader(
        str(KNOWLEDGE_BASE),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'},
        show_progress=True
    )
    
    documents = loader.load()
    
    for doc in documents:
        rel_path = Path(doc.metadata['source']).relative_to(KNOWLEDGE_BASE)
        doc.metadata['source'] = str(rel_path)
    
    print(f"✅ Loaded {len(documents)} documents")
    return documents

def create_vector_store():
    documents = fetch_documents()
    if not documents:
        return None
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")
    
    if DB_NAME.exists():
        print(f"🗑️ Removing existing vector database...")
        shutil.rmtree(DB_NAME, ignore_errors=True)
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_NAME)
    )
    
    count = vectorstore._collection.count()
    print(f"✅ Vectorstore created with {count} vectors")
    return vectorstore

if __name__ == "__main__":
    print("="*50)
    print("📚 Document Ingestion")
    print("="*50)
    create_vector_store()
    print("="*50)
    print("✅ Done! Run 'python app.py' to start")
    print("="*50)