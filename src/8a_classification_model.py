# Gerekli kütüphaneler
import pandas as pd
from pycaret.classification import *
import re

print("Hurdle Model - Aşama 1: Sınıflandırma Modeli Kurulumu Başladı...")

# --- 1. Veri Setini Yükleme ---
data_path = '/content/drive/MyDrive/Yarisma/datasets/train/final_dataset_for_training.csv'
try:
    df = pd.read_csv(data_path)
    print(f"Veri seti başarıyla yüklendi. Boyut: {df.shape}")
except FileNotFoundError:
    print(f"HATA: Dosya bulunamadı! Lütfen şu yolu kontrol edin: {data_path}")
    df = None

if df is not None:
    # --- YENİ ADIM: Sınıflandırma Hedef Değişkenini Oluşturma ---
    # LOG değişkenini kullanarak sızıntıyı önlüyoruz
    df['is_sale'] = (df['amount_new_house_transactions_log'] > 0).astype(int)
    print("Sınıflandırma için 'is_sale' hedef değişkeni oluşturuldu.")

    # --- Sütun Adlarını Temizleme ---
    df.columns = [re.sub(r'[^A-Za-z0-9_]+', '', col) for col in df.columns]
    print("Sütun adları, PyCaret için standartlaştırıldı.")

    # --- 2. Eğitim Verisini Ayırma ---
    train_data = df[df['year'] < 2024]
    print(f"PyCaret'e verilecek eğitim verisi boyutu: {train_data.shape}")

    # --- 3. PyCaret Sınıflandırma Ortamını Kurma ---
    target_variable = 'is_sale'
    
    # Sızıntıyı önlemek için tüm 'amount' ve 'num' sütunlarını yok sayıyoruz.
    # Model, satış olup olmadığını bu bilgilere bakmadan öğrenmeli.
    ignore_features = [col for col in df.columns if 'amount' in col or 'num_' in col or 'price' in col or 'area' in col or 'period' in col or 'construction' in col or 'planned' in col]
    ignore_features.append('sector')
    ignore_features.append('month')  # Zaman sızıntısı önlemi
    
    # Log features ekle (target hariç)
    log_features = [col for col in train_data.columns if '_log' in col and col != 'amount_new_house_transactions_log']
    ignore_features.extend(log_features)
    
    # Temporal features ekle
    for col in train_data.columns:
        if '_lag1' in col or 'rolling_mean3' in col:
            ignore_features.append(col)
    
    # Mevcut olanları filtrele
    ignore_features = [col for col in ignore_features if col in train_data.columns]

    print(f"{len(ignore_features)} adet özellik sızıntı önlemek için yok sayılacak.")

    print("PyCaret Sınıflandırma ortamı kuruluyor...")
    s = setup(data=train_data, 
              target=target_variable, 
              ignore_features=ignore_features, 
              session_id=123)

    # --- 4. Modelleri Karşılaştırma ---
    print("Farklı sınıflandırma modelleri karşılaştırılıyor...")
    # Default sorting kullanarak tüm modelleri dene
    best_model = compare_models()

    # --- 5. En İyi Modeli Raporlama ve Kaydetme ---
    print(f"\n--- EN İYİ SINIFLANDIRMA MODELİ ---")
    print(best_model)

    model_save_path = '/content/drive/MyDrive/Yarisma/models/classification_hurdle_model_v1'
    save_model(best_model, model_save_path)
    print(f"\nSınıflandırma modeli başarıyla şu yola kaydedildi: {model_save_path}")

    print("\nAşama 1 tamamlandı!")
