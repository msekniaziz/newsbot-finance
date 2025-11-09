"""
Agent 1: Retriever
Responsable du chargement, nettoyage et déduplication des données CSV
"""


import pandas as pd
import os
from pathlib import Path
from typing import List, Dict
import hashlib
import re

class RetrieverAgent:
    def __init__(self, raw_data_path: str = "data/raw", processed_data_path: str = "data/processed"):
        self.raw_data_path = Path(raw_data_path)
        self.processed_data_path = Path(processed_data_path)
        self.processed_data_path.mkdir(parents=True, exist_ok=True)
        
    def load_csv_files(self) -> List[pd.DataFrame]:
        """Charge tous les fichiers CSV du dossier raw"""
        csv_files = list(self.raw_data_path.glob("*.csv"))
        dataframes = []
        
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file, encoding='utf-8')
                df['source_file'] = csv_file.name
                dataframes.append(df)
                print(f"✅ Chargé: {csv_file.name} ({len(df)} lignes)")
            except Exception as e:
                print(f"❌ Erreur lors du chargement de {csv_file.name}: {e}")
                
        return dataframes
    
    def clean_text(self, text: str) -> str:
        """Nettoie et uniformise le texte"""
        if pd.isna(text):
            return ""
        
        text = str(text)
        # Supprime les espaces multiples
        text = re.sub(r'\s+', ' ', text)
        # Supprime les espaces en début et fin
        text = text.strip()
        # Supprime les caractères spéciaux problématiques
        text = text.replace('\n', ' ').replace('\r', ' ')
        
        return text
    
    def standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardise les noms de colonnes"""
        # Mapping des colonnes communes
        column_mapping = {
            'title': 'titre',
            'Title': 'titre',
            'TITLE': 'titre',
            'content': 'contenu',
            'Content': 'contenu',
            'text': 'contenu',
            'Text': 'contenu',
            'date': 'date_publication',
            'Date': 'date_publication',
            'published': 'date_publication',
            'url': 'url',
            'URL': 'url',
            'link': 'url',
            'source': 'source',
            'Source': 'source',
            'category': 'categorie',
            'Category': 'categorie',
        }
        
        # Renomme les colonnes si elles existent
        df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns}, inplace=True)
        
        # Nettoie les noms de colonnes
        df.columns = df.columns.str.strip().str.lower()
        
        return df
    
    def generate_hash(self, row: pd.Series) -> str:
        """Génère un hash unique pour détecter les doublons"""
        # Utilise titre + contenu pour l'unicité
        content = ""
        if 'titre' in row:
            content += str(row['titre'])
        if 'contenu' in row:
            content += str(row['contenu'])
            
        return hashlib.md5(content.encode()).hexdigest()
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Supprime les doublons basés sur le contenu"""
        print(f"📊 Lignes avant déduplication: {len(df)}")
        
        # Génère un hash pour chaque ligne
        df['hash'] = df.apply(self.generate_hash, axis=1)
        
        # Supprime les doublons
        df_unique = df.drop_duplicates(subset=['hash'], keep='first')
        df_unique = df_unique.drop(columns=['hash'])
        
        print(f"✨ Lignes après déduplication: {len(df_unique)}")
        print(f"🗑️  {len(df) - len(df_unique)} doublons supprimés")
        
        return df_unique
    
    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applique tous les nettoyages sur un DataFrame"""
        # Standardise les colonnes
        df = self.standardize_columns(df)
        
        # Nettoie les champs textuels
        text_columns = ['titre', 'contenu', 'source', 'categorie']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].apply(self.clean_text)
        
        # Supprime les lignes vides
        if 'titre' in df.columns and 'contenu' in df.columns:
            df = df[(df['titre'] != "") | (df['contenu'] != "")]
        
        # Convertit les dates si présentes
        if 'date_publication' in df.columns:
            df['date_publication'] = pd.to_datetime(df['date_publication'], errors='coerce')
        
        return df
    
    def process_and_save(self) -> str:
        """Pipeline complet: charge, nettoie, déduplique et sauvegarde"""
        print("🚀 Démarrage de l'Agent Retriever...")
        
        # Charge tous les CSV
        dataframes = self.load_csv_files()
        
        if not dataframes:
            print("❌ Aucun fichier CSV trouvé!")
            return None
        
        # Combine tous les DataFrames
        print("\n🔗 Fusion des données...")
        combined_df = pd.concat(dataframes, ignore_index=True)
        print(f"📊 Total lignes combinées: {len(combined_df)}")
        
        # Nettoie les données
        print("\n🧹 Nettoyage des données...")
        cleaned_df = self.clean_dataframe(combined_df)
        
        # Supprime les doublons
        print("\n🔍 Suppression des doublons...")
        final_df = self.remove_duplicates(cleaned_df)
        
        # Sauvegarde
        output_file = self.processed_data_path / "cleaned_data.csv"
        final_df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"\n💾 Données sauvegardées: {output_file}")
        print(f"✅ {len(final_df)} articles prêts pour l'analyse")
        
        return str(output_file)


if __name__ == "__main__":
    # Utilisation
    retriever = RetrieverAgent()
    output_path = retriever.process_and_save()
    print(f"\n🎉 Agent Retriever terminé! Fichier: {output_path}")