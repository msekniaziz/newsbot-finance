"""
RAG module for Analyst Agent
----------------------------

• Loads analyzed articles from Analyst (CSV)
• Converts them into embeddings using open-source model
• Stores/retrieves them in a persistent ChromaDB vector store
• Uses openai/gpt-4.1 (via LiteLLM proxy) for reasoning
-------------------------------------------------------

"""

import os
import sys
import pandas as pd
from pathlib import Path
from typing import List
from dotenv import load_dotenv

# === Define paths ===

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ENV_PATH = ROOT_DIR / ".env"
DATA_ANALYSIS_PATH = ROOT_DIR / "data" / "analysis"
PERSIST_DIR = ROOT_DIR / "chroma_db"

# === Load .env ===

if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
    print(f"✅ .env loaded from {ENV_PATH}")
else:
    print("⚠️ .env file not found at", ENV_PATH)

# === Import dependencies ===

try:
    from langchain_openai import ChatOpenAI
    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_core.documents import Document
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough
    print("✅ LangChain + Chroma + HuggingFace imports successful.\n")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("💡 Run: pip install langchain-community langchain-openai chromadb sentence-transformers")
    sys.exit(1)

# === Class: RAGAnalyst ===

class RAGAnalyst:
    def __init__(self):
        """Initialize RAGAnalyst with open-source embeddings + GPT-4.1."""
        self.data_path = DATA_ANALYSIS_PATH
        self.persist_directory = str(PERSIST_DIR)
        self.api_key = os.getenv("LITELLM_API_KEY")
        self.api_base = os.getenv("LITELLM_API_BASE")

        if not self.api_key or not self.api_base:
            raise ValueError("❌ LITELLM_API_KEY or LITELLM_API_BASE missing in .env")

        print("\n🔧 CONFIGURATION")
        print("=" * 60)
        print(f"   LLM Model: openai/gpt-4.1")
        print(f"   Embeddings: sentence-transformers/all-MiniLM-L6-v2")
        print(f"   Chroma Directory: {self.persist_directory}")
        print("=" * 60 + "\n")

        # Initialize models
        self.llm = self._initialize_llm()
        self.embeddings = self._initialize_embeddings()
        self.vectorstore = None

        # Define RAG prompt
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert financial analyst.

You interpret and summarize insights from contextual data (articles, reports).
Be concise, data-driven, and structured."""
            ),
            (
                "user",
                "Context:\n{context}\n\nQuestion:\n{question}\n\nProvide a structured insight."
            ),
        ])

    # === Initialize models ===
    def _initialize_llm(self):
        """Initialize the openai/gpt-4.1 model via LiteLLM proxy."""
        try:
            llm = ChatOpenAI(
                model="openai/gpt-4.1",
                api_key=self.api_key,
                base_url=self.api_base,
                temperature=0.3,
                max_retries=3,
                request_timeout=120,
            )
            print("✅ Model openai/gpt-4.1 initialized via LiteLLM proxy.")
            return llm
        except Exception as e:
            raise RuntimeError(f"❌ Error initializing LLM: {e}")

    def _initialize_embeddings(self):
        """Initialize open-source embedding model (Hugging Face)."""
        try:
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            print("✅ Open-source embeddings initialized: all-MiniLM-L6-v2")
            return embeddings
        except Exception as e:
            raise RuntimeError(f"❌ Error initializing embeddings: {e}")

    # === Load documents from Analyst output ===
    def load_documents(self) -> List[Document]:
        """Load analyzed CSV from Analyst agent and convert to LangChain Documents."""
        analyzed_file = self.data_path / "analyzed_articles.csv"
        if not analyzed_file.exists():
            raise FileNotFoundError(f"❌ File not found: {analyzed_file}")

        df = pd.read_csv(analyzed_file)
        documents = []
        for _, row in df.iterrows():
            text = f"""
Title: {row.get('titre', 'N/A')}
Summary: {row.get('resume', 'N/A')}
Sentiment: {row.get('sentiment', 'N/A')} (Score: {row.get('score_sentiment', 0.0)})
Categories: {row.get('categories', 'N/A')}
Keywords: {row.get('mots_cles', 'N/A')}
Themes: {row.get('themes_principaux', 'N/A')}
""".strip()

            doc = Document(page_content=text, metadata={"title": row.get('titre', '')})
            documents.append(doc)

        print(f"✅ {len(documents)} documents loaded from {analyzed_file}")
        return documents

    # === Build or load ChromaDB ===
    def build_vectorstore(self):
        """Create or load ChromaDB vectorstore."""
        if os.path.exists(self.persist_directory):
            print("📂 Loading existing Chroma vectorstore...")
            try:
                self.vectorstore = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings,
                )
                print("✅ Vectorstore loaded successfully.\n")
            except Exception as e:
                print(f"⚠️ Error loading existing vectorstore: {e}, recreating...")
                import shutil
                shutil.rmtree(self.persist_directory)
                self.build_vectorstore()
        else:
            print("🆕 Creating new Chroma vectorstore...")
            docs = self.load_documents()
            self.vectorstore = Chroma.from_documents(
                documents=docs,
                embedding=self.embeddings,
                persist_directory=self.persist_directory,
            )
            print("✅ New vectorstore created and persisted.\n")

    # === Retrieval ===
    def retrieve_context(self, query: str, k: int = 5):
        """Retrieve top-k relevant docs."""
        if not self.vectorstore:
            self.build_vectorstore()
        return self.vectorstore.similarity_search(query, k=k)

    # === RAG reasoning ===
    def run_query(self, question: str):
        """Run retrieval + generation pipeline."""
        docs = self.retrieve_context(question)
        context = "\n\n".join([doc.page_content for doc in docs])

        rag_chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        print(f"🔎 Query: {question}\n")
        answer = rag_chain.invoke({"context": context, "question": question})
        print(f"💡 Insight:\n{answer}\n")
        return answer

# === Entry point ===

if __name__ == "__main__":
    print("\n🤖 Launching Analyst RAG Agent...\n")

    try:
        rag = RAGAnalyst()
        rag.build_vectorstore()
        question = "What financial and technology trends are emerging from recent articles?"
        rag.run_query(question)
    except Exception as e:
        print(f"❌ Execution failed: {e}")
        import traceback
        traceback.print_exc()
