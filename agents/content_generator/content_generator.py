# content_generator.py

import os
import json
import base64
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import requests

# ============================================================
# 🔧 1. Chargement des variables d'environnement et configuration
# ============================================================
load_dotenv()

API_KEY = os.getenv("LITELLM_API_KEY")
API_BASE = os.getenv("LITELLM_API_BASE", "https://llmproxy.ai.orange/v1")

# Dossier d'images
IMAGE_DIR = os.path.join("data", "images")
os.makedirs(IMAGE_DIR, exist_ok=True)

# ============================================================
# 🧠 2. Initialisation du modèle d'embedding
# ============================================================
print("🔄 Chargement du modèle d'embedding...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Modèle d’embedding chargé : all-MiniLM-L6-v2")

# ============================================================
# 🧩 3. Chargement de la base vectorielle Chroma existante
# ============================================================
print("🔄 Connexion à la base vectorielle locale...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)
print(f"✅ Base vectorielle connectée : {len(vectordb.get()['ids'])} documents disponibles")

# ============================================================
# 🎨 4. Fonction de génération d'image via DALL·E-3
# ============================================================
def generate_image(prompt: str, image_path: str):
    """Génère une image à partir d'un prompt et l'enregistre dans data/images/"""
    endpoints = ["/images", "/images/generations", "/generate"]

    for endpoint in endpoints:
        try:
            url = f"{API_BASE}{endpoint}"
            headers = {
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": "openai/dall-e-3",
                "prompt": prompt,
                "n": 1,
                "size": "1024x1024"
            }

            response = requests.post(url, headers=headers, json=payload)

            if response.status_code == 200:
                data = response.json()

                # Tentative de lecture d'image encodée (selon format LiteLLM)
                b64_image = None
                if "data" in data:
                    if isinstance(data["data"], list) and "b64_json" in data["data"][0]:
                        b64_image = data["data"][0]["b64_json"]
                elif "image" in data:
                    b64_image = data["image"]

                if b64_image:
                    image_data = base64.b64decode(b64_image)
                    with open(image_path, "wb") as f:
                        f.write(image_data)
                    print(f"✅ Image enregistrée : {image_path}")
                    return image_path

            print(f"⚠️ Tentative échouée sur endpoint {endpoint} (code {response.status_code})")

        except Exception as e:
            print(f"❌ Erreur endpoint {endpoint} : {e}")

    print("❌ Échec de génération d'image sur tous les endpoints.")
    return None

# ============================================================
# 💬 5. Interaction utilisateur et recherche
# ============================================================
def main():
    print("\n💬 Entrez un prompt (ex: 'tendances des taux d’intérêt') :")
    query = input("> ").strip()
    if not query:
        print("❌ Prompt vide. Fin du programme.")
        return

    # Récupération des documents les plus proches
    docs = vectordb.similarity_search(query, k=3)
    if not docs:
        print("❌ Aucun document trouvé.")
        return

    # Sélection du meilleur résultat
    best_doc = docs[0]
    print("\n🧠 Article le plus similaire trouvé :")
    print(f"👉 {best_doc.metadata.get('title', 'Titre inconnu')}")
    print(f"📄 Extrait : {best_doc.page_content[:200]}...")

    # Détermination du thème
    theme = best_doc.metadata.get("theme", best_doc.metadata.get("title", "Finance"))

    # Génération d'image liée au thème
    print(f"\n🎨 Génération d'image pour le thème : {theme}")
    image_filename = f"{theme.replace(' ', '_')}.png"
    image_path = os.path.join(IMAGE_DIR, image_filename)

    generate_image(theme, image_path)

    print("\n🎯 Résumé final :")
    print(f"Thème : {theme}")
    print(f"Titre : {best_doc.metadata.get('title', 'Titre inconnu')}")
    print(f"Image : {image_path if os.path.exists(image_path) else 'Non générée'}")


# ============================================================
# 🚀 Lancement
# ============================================================
if __name__ == "__main__":
    main()
