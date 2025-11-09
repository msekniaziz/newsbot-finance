"""
Agent 2: Analyst - VERSION FINALE AVEC RAG
Analyse les articles avec LangChain + LiteLLM Proxy (openai/gpt-4.1)
et enrichit les résultats via RAG (vertex_ai/text-multilingual-embedding-002)
"""

import pandas as pd
import os
import sys
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv

# === Détection racine du projet ===
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))
ENV_PATH = ROOT_DIR / ".env"
DATA_PROCESSED_PATH = ROOT_DIR / "data" / "processed"
DATA_ANALYSIS_PATH = ROOT_DIR / "data" / "analysis"

# === Chargement du .env ===
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
else:
    print(f"⚠️ Fichier .env introuvable à {ENV_PATH}")

# === Imports LangChain (v1.x) ===
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import PydanticOutputParser
    from pydantic import BaseModel, Field
    from tqdm import tqdm
    print("✅ Imports réussis : LangChain 1.x et dépendances\n")
except ImportError as e:
    print(f"❌ Erreur d'import: {e}")
    print("💡 Exécute : pip install langchain-core langchain-openai pydantic tqdm")
    sys.exit(1)

# === Import du module RAG ===
from agents.analyst.rag import RAGAnalyst


# === Modèle de sortie JSON ===
class ArticleAnalysis(BaseModel):
    resume: str = Field(description="Résumé concis de l'article en 2-3 phrases")
    sentiment: str = Field(description="Sentiment: positif, négatif ou neutre")
    score_sentiment: float = Field(description="Score de sentiment entre -1 et 1")
    categories: List[str] = Field(description="Liste de catégories (finance, tech, etc.)")
    mots_cles: List[str] = Field(description="5-10 mots-clés principaux")
    themes_principaux: List[str] = Field(description="2-3 thèmes principaux")
    contexte_enrichi: str = Field(description="Informations additionnelles issues du RAG", default="")


# === Classe principale ===
class AnalystAgent:
    def __init__(
        self,
        model: str = "openai/gpt-4.1",
        processed_data_path: Path = DATA_PROCESSED_PATH,
        analysis_output_path: Path = DATA_ANALYSIS_PATH,
        api_key: str = None,
        api_base: str = None,
    ):
        self.processed_data_path = processed_data_path
        self.analysis_output_path = analysis_output_path
        self.analysis_output_path.mkdir(parents=True, exist_ok=True)

        self.api_key = api_key or os.getenv("LITELLM_API_KEY")
        self.api_base = api_base or os.getenv("LITELLM_API_BASE")

        if not self.api_key:
            raise ValueError("❌ Variable LITELLM_API_KEY manquante dans .env")
        if not self.api_base:
            raise ValueError("❌ Variable LITELLM_API_BASE manquante dans .env")

        print("\n🔧 CONFIGURATION ANALYST")
        print("=" * 70)
        print(f"   Modèle: {model}")
        print(f"   API Base: {self.api_base}")
        print(f"   API Key: {self.api_key[:10]}... (masquée)")
        print("=" * 70 + "\n")

        # Initialisation du LLM
        try:
            self.llm = ChatOpenAI(
                model=model,
                temperature=0.3,
                openai_api_key=self.api_key,
                openai_api_base=self.api_base,
                max_retries=3,
                request_timeout=120,
            )
            print("✅ LLM openai/gpt-4.1 initialisé avec succès\n")
        except Exception as e:
            raise RuntimeError(f"❌ Erreur d'initialisation du LLM: {e}")

        # Initialisation du parser
        self.parser = PydanticOutputParser(pydantic_object=ArticleAnalysis)

        # Prompt de base
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """Tu es un analyste expert.
                Analyse chaque article et fournis une sortie JSON conforme au format demandé.
                {format_instructions}
                """,
            ),
            (
                "user",
                """Analyse cet article:
                Titre: {titre}
                Contenu: {contenu}
                """,
            ),
        ])

        # Initialisation du moteur RAG
        try:
            self.rag = RAGAnalyst()
            print("🧠 Moteur RAG initialisé avec succès.")
        except Exception as e:
            print(f"⚠️ Impossible d'initialiser le RAG : {e}")
            self.rag = None

    # === Chargement du CSV prétraité ===
    def load_processed_data(self) -> pd.DataFrame:
        file_path = self.processed_data_path / "cleaned_data.csv"
        if not file_path.exists():
            raise FileNotFoundError(f"❌ Fichier introuvable: {file_path}")
        df = pd.read_csv(file_path)
        df = self._detect_and_standardize_columns(df)
        print(f"✅ {len(df)} articles chargés depuis {file_path}")
        return df

    # === Standardisation des colonnes ===
    def _detect_and_standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df.columns = df.columns.str.lower().str.strip()
        if "titre" not in df.columns:
            for c in df.columns:
                if "title" in c:
                    df = df.rename(columns={c: "titre"})
        if "contenu" not in df.columns:
            for c in df.columns:
                if "content" in c or "text" in c:
                    df = df.rename(columns={c: "contenu"})
        if "contenu" not in df.columns:
            raise ValueError("❌ Aucune colonne 'contenu' détectée.")
        return df

    # === Analyse d'un article avec enrichissement RAG ===
    def analyze_article(self, titre: str, contenu: str) -> Dict:
        titre = str(titre or "Sans titre")
        contenu = str(contenu or "")
        contenu_tronque = contenu[:3000] if len(contenu) > 3000 else contenu

        chain = self.prompt | self.llm | self.parser

        try:
            result = chain.invoke({
                "titre": titre,
                "contenu": contenu_tronque,
                "format_instructions": self.parser.get_format_instructions(),
            }).model_dump()
        except Exception as e:
            print(f"⚠️ Erreur d'analyse ({titre[:50]}...): {e}")
            result = {
                "resume": titre[:200],
                "sentiment": "neutre",
                "score_sentiment": 0.0,
                "categories": ["non_classé"],
                "mots_cles": [],
                "themes_principaux": [],
                "contexte_enrichi": "",
            }

        # Ajout du contexte RAG si disponible
        if self.rag:
            rag_query = f"Fournis un contexte supplémentaire ou des tendances liées à l'article suivant : {titre}. Contenu : {contenu_tronque[:1000]}"
            rag_result = self.rag.run_query(rag_query)
            result["contexte_enrichi"] = rag_result

        return result

    # === Analyse en lot ===
    def analyze_batch(self, df: pd.DataFrame, max_articles: int = None) -> pd.DataFrame:
        if max_articles is not None:
            df = df.head(max_articles)
            print(f"⚡ Analyse limitée aux {max_articles} premiers articles")

        analyses = []
        print("🧠 Lancement de l'analyse...")
        for _, row in tqdm(df.iterrows(), total=len(df)):
            res = self.analyze_article(row["titre"], row["contenu"])
            analyses.append(res)

        analysis_df = pd.DataFrame(analyses)
        return pd.concat([df.reset_index(drop=True), analysis_df], axis=1)

    # === Sauvegarde ===
    def save_results(self, df: pd.DataFrame):
        output_csv = self.analysis_output_path / "analyzed_articles.csv"
        df.to_csv(output_csv, index=False, encoding="utf-8")
        print(f"💾 Résultats sauvegardés dans {output_csv}")
        return output_csv

    # === Exécution complète ===
    def run(self, max_articles: int = None):
        df = self.load_processed_data()
        analyzed_df = self.analyze_batch(df, max_articles=max_articles)
        return self.save_results(analyzed_df)


# === Point d'entrée ===
if __name__ == "__main__":
    print("\n🤖 Lancement de l'Agent Analyst (avec RAG)...\n")

    api_key = os.getenv("LITELLM_API_KEY")
    api_base = os.getenv("LITELLM_API_BASE")

    if not api_key or not api_base:
        print("❌ Les variables LITELLM_API_KEY ou LITELLM_API_BASE sont manquantes.")
        sys.exit(1)

    try:
        agent = AnalystAgent(api_key=api_key, api_base=api_base)
        result_path = agent.run(max_articles=10)
        print(f"\n✅ Analyse terminée avec succès ! Résultats → {result_path}\n")
    except Exception as e:
        print(f"❌ Échec de l'exécution : {e}")
        sys.exit(1)
