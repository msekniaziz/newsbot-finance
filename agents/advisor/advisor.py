"""
Agent 3 : Advisor
Analyse les résultats du LLM (analyzed_articles.csv)
et produit des insights stratégiques et tendances globales.
"""

import os
import sys
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

# === Racines ===
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ENV_PATH = ROOT_DIR / ".env"
DATA_ANALYSIS_PATH = ROOT_DIR / "data" / "analysis"
DATA_ADVICE_PATH = ROOT_DIR / "data" / "advice"
DATA_ADVICE_PATH.mkdir(parents=True, exist_ok=True)

# === Chargement .env ===
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
else:
    print(f"⚠️ Fichier .env introuvable à {ENV_PATH}")

# === Imports LangChain ===
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
except ImportError as e:
    print(f"❌ Erreur d'import: {e}")
    print("💡 Exécute : pip install langchain-core langchain-openai tqdm")
    sys.exit(1)


class AdvisorAgent:
    def __init__(self, model="openai/gpt-4.1"):
        self.api_key = os.getenv("LITELLM_API_KEY")
        self.api_base = os.getenv("LITELLM_API_BASE")

        if not self.api_key or not self.api_base:
            raise ValueError("❌ Variables d'environnement manquantes : LITELLM_API_KEY ou LITELLM_API_BASE")

        print("\n🔧 CONFIGURATION ADVISOR")
        print("======================================================================")
        print(f"   Modèle: {model}")
        print(f"   API Base: {self.api_base}")
        print(f"   API Key: {self.api_key[:10]}... (masquée)")
        print("======================================================================\n")

        self.llm = ChatOpenAI(
            model=model,
            temperature=0.4,
            openai_api_key=self.api_key,
            openai_api_base=self.api_base,
            max_retries=3,
        )

    def load_analyzed_data(self) -> pd.DataFrame:
        file_path = DATA_ANALYSIS_PATH / "analyzed_articles.csv"
        if not file_path.exists():
            raise FileNotFoundError(f"❌ Fichier introuvable : {file_path}")
        df = pd.read_csv(file_path)
        print(f"✅ {len(df)} analyses chargées depuis {file_path}")
        return df

    def group_by_theme(self, df: pd.DataFrame) -> dict:
        theme_groups = {}
        for _, row in df.iterrows():
            for theme in str(row.get("themes_principaux", "")).split(","):
                theme = theme.strip()
                if not theme:
                    continue
                if theme not in theme_groups:
                    theme_groups[theme] = []
                theme_groups[theme].append(row["resume"])
        print(f"📚 {len(theme_groups)} thèmes détectés.")
        return theme_groups

    def analyze_themes(self, theme_groups: dict) -> list:
        results = []
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """Tu es un analyste stratégique.
                Ton rôle est de synthétiser les tendances majeures et insights à partir d’articles regroupés par thème.
                Rédige un texte clair et analytique (3-5 phrases) par thème.
                """,
            ),
            (
                "user",
                "Thème : {theme}\nArticles :\n{articles}\n\nDonne une synthèse des tendances pour ce thème :"
            ),
        ])

        for theme, articles in tqdm(theme_groups.items(), desc="Analyse des thèmes"):
            text_input = "\n\n".join(articles[:10])  # Limite à 10 articles pour rester concis
            chain = prompt | self.llm
            result = chain.invoke({"theme": theme, "articles": text_input})
            results.append({
                "theme": theme,
                "insight": result.content.strip()
            })

        return results

    def save_results(self, results: list):
        output_csv = DATA_ADVICE_PATH / "advisor_summary.csv"
        pd.DataFrame(results).to_csv(output_csv, index=False, encoding="utf-8")
        print(f"💾 Résultats sauvegardés dans {output_csv}")
        return output_csv

    def run(self):
        df = self.load_analyzed_data()
        theme_groups = self.group_by_theme(df)
        results = self.analyze_themes(theme_groups)
        return self.save_results(results)


# === Point d'entrée ===
if __name__ == "__main__":
    print("\n🤖 Lancement de l'Agent Advisor...\n")
    try:
        advisor = AdvisorAgent()
        result_path = advisor.run()
        print(f"\n✅ Conseils stratégiques générés avec succès ! Résultats → {result_path}\n")
    except Exception as e:
        print(f"❌ Échec de l'exécution : {e}")
        sys.exit(1)
