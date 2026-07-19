import json
from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv(override=True)

MODEL = "llama3.2"
DB_NAME = str(Path(__file__).parent.parent / "vector_db")

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

RETRIEVAL_K = 10  # Chunks to fetch per query variant
FINAL_K = 5       # Final high-relevance chunks to pass to the LLM

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance, and completeness. Make sure it answers the question fully based on the context.
If you don't know the answer, explicitly say so.

Context:
{context}
"""

vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
llm = ChatOllama(model=MODEL, temperature=0.1)


def rewrite_query(question: str, history: list[dict] = []) -> str:
    """Refine user input to be a specific query optimized for vector search."""
    prompt = f"""
You are an expert search query optimizer for a company called Insurellm.
Review the following conversation history and current question, then generate a single, short, optimized question focused strictly on core factual keywords to search a vector database.

Conversation History: {history}
Current Question: {question}

Respond ONLY with the optimized, plain text search query. Do not include quotes, preamble, or explanations.
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content.strip()


def merge_chunks(chunks1: list[Document], chunks2: list[Document]) -> list[Document]:
    """Combines two document lists while completely eliminating duplicate contents."""
    seen = set()
    merged = []
    for doc in chunks1 + chunks2:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            merged.append(doc)
    return merged


def rerank(question: str, chunks: list[Document]) -> list[Document]:
    """Uses the local LLM to dynamically re-rank documents by contextual relevance."""
    if not chunks:
        return []
        
    prompt = f"""
You are a document re-ranker. Rank the following chunks by their contextual relevance to this question: "{question}"
Return a valid JSON array of numbers indicating the 1-based indices of the chunks ordered from MOST relevant to LEAST relevant.

Example output format: [3, 1, 2]

Chunks to rank:
"""
    for index, chunk in enumerate(chunks):
        prompt += f"\n# CHUNK ID {index + 1}:\nSource: {chunk.metadata.get('source')}\nContent: {chunk.page_content}\n"
        
    prompt += "\nRespond ONLY with the raw JSON array containing all IDs, nothing else."
    
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        clean_reply = response.content.strip()
        # Clean potential markdown block formatting from local LLM output
        if clean_reply.startswith("```"):
            clean_reply = clean_reply.split("\n")[1:-1][0]
        
        order = json.loads(clean_reply)
        return [chunks[int(i) - 1] for i in order if 0 < int(i) <= len(chunks)]
    except Exception:
        # Fallback gracefully to original retrieval order if JSON parser struggles
        return chunks


def fetch_context(original_question: str, history: list[dict] = []) -> list[Document]:
    """Executes multi-query expansion, duplicate filtering, and advanced reranking."""
    rewritten_question = rewrite_query(original_question, history)
    
    # Dual vector database lookups (Expansion)
    chunks_original = retriever.invoke(original_question)
    chunks_rewritten = retriever.invoke(rewritten_question)
    
    # Deduplication and Ranking
    all_chunks = merge_chunks(chunks_original, chunks_rewritten)
    reranked_chunks = rerank(original_question, all_chunks)
    
    return reranked_chunks[:FINAL_K]


def answer_question(question: str, history: list[dict] = []) -> tuple[str, list[Document]]:
    """Generates the final conversational response supported by the optimized context."""
    docs = fetch_context(question, history)
    context_str = "\n\n".join(f"Extract from {doc.metadata.get('source', 'unknown')}:\n{doc.page_content}" for doc in docs)
    
    system_prompt = SYSTEM_PROMPT.format(context=context_str)
    
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=question))
    
    response = llm.invoke(messages)
    return response.content, docs