"""
main.py — Orchestrateur complet du pipeline RAG (Retriever → Analyst → Advisor → Content Generator)
"""

import sys
from pathlib import Path
from dotenv import load_dotenv

# === Initialisation des chemins ===

ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR / "agents"))

# === Chargement des variables d'environnement ===

load_dotenv(ROOT_DIR / ".env")

# === Importation des agents ===

try:
    from retriever.retriever import RetrieverAgent
    from analyst.analyst import AnalystAgent
    from advisor.advisor import AdvisorAgent
    from content_generator.content_generator import ContentGeneratorAgent
except ImportError as e:
    print(f"❌ Erreur d'import des agents : {e}")
    sys.exit(1)

# === Point d'entrée principal ===

if __name__ == "__main__":
    print("\n🤖 Lancement du pipeline complet RAG Newsletter...\n")

    # --- Étape 1 : Retriever ---
    print("📂 Étape 1 : Nettoyage et préparation des données brutes")
    retriever = RetrieverAgent()
    processed_path = retriever.process_and_save()
    print(f"✅ Données nettoyées et stockées dans : {processed_path}")

    # --- Étape 2 : Analyst ---
    print("\n📊 Étape 2 : Analyse des textes et génération de résumés")
    analyst = AnalystAgent()
    analyzed_data = analyst.run()
    print("✅ Analyses et résumés générés avec succès.")

    # --- Étape 3 : Advisor ---
    print("\n🧠 Étape 3 : Interprétation stratégique des résultats")
    advisor = AdvisorAgent()
    insights = advisor.run()
    print("✅ Conseils et tendances détectés avec succès.")

    # --- Étape 4 : Content Generator ---
    print("\n✍️ Étape 4 : Génération de la newsletter finale (HTML + images)")
    content_gen = ContentGeneratorAgent()
    newsletter_path = content_gen.run()
    print(f"✅ Newsletter générée avec succès dans : {newsletter_path}")

    print("\n🎉 Pipeline RAG complet terminé avec succès !\n")
