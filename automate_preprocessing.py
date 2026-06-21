import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

def main():
    print("Mulai proses preprocessing data...")
    
    # 1. BACA DATA MENTAH
    # Pastikan file raw_data.csv ada di folder yang sama
    raw_path = 'raw_data.csv'
    if not os.path.exists(raw_path):
        print(f"File {raw_path} tidak ditemukan!")
        return
        
    df = pd.read_csv(raw_path)
    print("Data awal:")
    print(df.head())

    # 2. PREPROCESSING: Isi data kosong (Missing Values) dengan nilai rata-rata
    df_clean = df.fillna(df.mean())
    
    # 3. PREPROCESSING: Standarisasi (Scaling) fitur Umur dan Pengalaman
    scaler = StandardScaler()
    # Kita scale kolom Umur dan Pengalaman aja
    df_clean[['Umur', 'Pengalaman']] = scaler.fit_transform(df_clean[['Umur', 'Pengalaman']])
    
    print("\nData setelah di-preprocessing:")
    print(df_clean.head())

    # 4. SIMPAN DATA BERSIH
    output_path = 'dataset_preprocessing.csv'
    df_clean.to_csv(output_path, index=False)
    print(f"\nSukses! Data bersih berhasil disimpan di: {output_path}")

if __name__ == "__main__":
    main()