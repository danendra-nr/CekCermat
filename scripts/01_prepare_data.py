import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from cekcermat.preprocess.text_cleaner import clean_text

def prepare_datasets(random_state=42):
    print("=== 1. Membaca Dataset Asli ===")
    tbh_path = "data/Cleaned/dataset_turnbackhoax_10_cleaned.xlsx"
    cnn_path = "data/Cleaned/dataset_cnn_10k_cleaned.xlsx"
    kompas_path = "data/Cleaned/dataset_kompas_4k_cleaned.xlsx"
    tempo_path = "data/Cleaned/dataset_tempo_6k_cleaned.xlsx"
    
    # 1. Baca TurnBackHoax
    df_tbh = pd.read_excel(tbh_path)
    # Filter kategori politik == 1 sesuai proposal (2.251 artikel)
    df_hoax = df_tbh[df_tbh['politik'] == 1].copy()
    print(f"Total Hoaks Politik (TurnBackHoax): {len(df_hoax)}")
    
    # Imputasi fallback teks hoaks: jika Clean Narasi/Narasi kosong/terlalu pendek, gunakan FullText
    def get_hoax_text(row):
        for col in ['Clean Narasi', 'Narasi', 'FullText']:
            val = str(row.get(col, '')).strip()
            if val and val != 'nan' and len(val) >= 20:
                return val
        return str(row.get('FullText', ''))

    df_hoax['raw_content'] = df_hoax.apply(get_hoax_text, axis=1)
    df_hoax['label'] = 1  # 1 = HOAKS
    df_hoax['source'] = 'TurnBackHoax'
    df_hoax = df_hoax[['Title', 'raw_content', 'label', 'source']].copy()
    
    # 2. Baca Berita Valid (CNN, Kompas, Tempo)
    df_cnn = pd.read_excel(cnn_path)
    df_cnn['source'] = 'CNN Indonesia'
    df_kompas = pd.read_excel(kompas_path)
    df_kompas['source'] = 'Kompas'
    df_tempo = pd.read_excel(tempo_path)
    df_tempo['source'] = 'Tempo'
    
    def get_valid_text(row):
        for col in ['text_new', 'FullText']:
            val = str(row.get(col, '')).strip()
            if val and val != 'nan' and len(val) >= 20:
                return val
        return str(row.get('FullText', ''))
        
    for df in [df_cnn, df_kompas, df_tempo]:
        df['raw_content'] = df.apply(get_valid_text, axis=1)
        df['label'] = 0  # 0 = VALID
    
    df_valid_all = pd.concat([
        df_cnn[['Title', 'raw_content', 'label', 'source']],
        df_kompas[['Title', 'raw_content', 'label', 'source']],
        df_tempo[['Title', 'raw_content', 'label', 'source']]
    ], ignore_index=True)
    print(f"Total Berita Valid Asli (CNN + Kompas + Tempo): {len(df_valid_all)}")
    
    # Hapus duplikat dan baris kosong
    df_hoax.drop_duplicates(subset=['Title'], inplace=True)
    df_hoax = df_hoax[df_hoax['raw_content'].str.len() > 15].copy()
    
    df_valid_all.drop_duplicates(subset=['Title'], inplace=True)
    df_valid_all = df_valid_all[df_valid_all['raw_content'].str.len() > 15].copy()
    
    print(f"Hoaks setelah deduplikasi: {len(df_hoax)}")
    print(f"Valid setelah deduplikasi: {len(df_valid_all)}")
    
    # 3. Lakukan Preprocessing teks
    print("\n=== 2. Menjalankan Preprocessing NLP (Case folding, cleaning, stopword) ===")
    df_hoax['cleaned_text'] = df_hoax['raw_content'].apply(clean_text)
    df_valid_all['cleaned_text'] = df_valid_all['raw_content'].apply(clean_text)
    
    # Filter lagi jika ada yang kosong setelah dibersihkan
    df_hoax = df_hoax[df_hoax['cleaned_text'].str.strip().str.len() > 5].copy()
    df_valid_all = df_valid_all[df_valid_all['cleaned_text'].str.strip().str.len() > 5].copy()
    
    n_hoax = len(df_hoax)
    print(f"Jumlah final data hoaks valid: {n_hoax}")
    
    # 4. Sampling Data Seimbang (Balanced Dataset: 1:1)
    df_valid_sampled = df_valid_all.sample(n=n_hoax, random_state=random_state)
    
    df_balanced = pd.concat([df_hoax, df_valid_sampled], ignore_index=True)
    df_balanced = df_balanced.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    
    # Imbalanced Dataset (Semua data valid + hoaks)
    df_imbalanced = pd.concat([df_hoax, df_valid_all], ignore_index=True)
    df_imbalanced = df_imbalanced.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    
    os.makedirs('data/processed', exist_ok=True)
    df_balanced.to_csv('data/processed/dataset_balanced.csv', index=False)
    df_imbalanced.to_csv('data/processed/dataset_imbalanced.csv', index=False)
    
    print(f"Dataset Balanced tersimpan: {df_balanced.shape} (Hoaks: {(df_balanced['label']==1).sum()}, Valid: {(df_balanced['label']==0).sum()})")
    print(f"Dataset Imbalanced tersimpan: {df_imbalanced.shape} (Hoaks: {(df_imbalanced['label']==1).sum()}, Valid: {(df_imbalanced['label']==0).sum()})")

if __name__ == "__main__":
    prepare_datasets()
