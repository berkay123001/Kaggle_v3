# Gerekli kütüphaneler
import pandas as pd
from pycaret.regression import *
import re # Sütun adlarını temizlemek için

print("PyCaret ile Baseline Model Kurulumu Başladı... (v5 - Final Sızıntı Kontrolü)")

# --- 1. Veri Setini Yükleme ---
data_path = '/content/drive/MyDrive/Yarisma/datasets/train/final_dataset_for_training.csv'
try:
    df = pd.read_csv(data_path)
    print(f"Veri seti başarıyla yüklendi. Boyut: {df.shape}")
except FileNotFoundError:
    print(f"HATA: Dosya bulunamadı! Lütfen şu yolu kontrol edin: {data_path}")
    df = None

if df is not None:
    # --- Sütun Adlarını Temizleme ---
    df.columns = [re.sub(r'[^A-Za-z0-9_]+', '', col) for col in df.columns]
    print("Sütun adları, PyCaret için standartlaştırıldı.")

    # --- 2. Eğitim Verisini Ayırma ---
    train_data = df[df['year'] < 2024]
    print(f"PyCaret'e verilecek eğitim verisi boyutu: {train_data.shape}")

    # --- 3. NİHAİ PyCaret Ortamını Kurma ---
    target_variable = 'amount_new_house_transactions_log'
    
    # --- NİHAİ ignore_features listesi ---
    # Hata mesajından gelen ve sızıntı yaratacak TÜM sütunları ekliyoruz.
    ignore_features = [
        # Orijinal hedefler ve direkt ilişkili sütunlar
        'num_new_house_transactions', 
        'amount_new_house_transactions',
        'price_new_house_transactions',
        'area_new_house_transactions',
        'area_per_unit_new_house_transactions',
        'total_price_per_unit_new_house_transactions',
        'num_new_house_available_for_sale',
        'area_new_house_available_for_sale',
        'period_new_house_sell_through',
        
        # Diğer işlem türlerine ait, tahmin anında bilinmeyecek bilgiler
        'num_pre_owned_house_transactions', 
        'amount_pre_owned_house_transactions',
        'price_pre_owned_house_transactions',
        'area_pre_owned_house_transactions',
        'num_land_transactions', 
        'transaction_amount',
        'construction_area',
        'planned_building_area',
        
        'sector', # Kimlik
        'month'   # Zaman bilgisi sızıntı yaratabilir
    ]

    # Log dönüşümü yapılmış sızıntı yaratabilecek sütunları da otomatik olarak listeye ekliyoruz.
    log_cols_in_df = [col for col in train_data.columns if '_log' in col]
    for col in log_cols_in_df:
        if col != target_variable:
            ignore_features.append(col)

    # LAG ve ROLLING features kontrolü (riskli temporal features)
    risky_temporal_features = []
    for col in train_data.columns:
        if '_lag1' in col or 'rolling_mean3' in col:
            risky_temporal_features.append(col)
    
    ignore_features.extend(risky_temporal_features)
    
    print(f"⚠️ Riskli temporal features: {len(risky_temporal_features)}")
    print(f"🚫 Toplam yasaklı feature: {len(ignore_features)}")

    print("PyCaret ortamı kuruluyor... Bu işlem birkaç dakika sürebilir.")
    s = setup(data=train_data, 
              target=target_variable, 
              ignore_features=ignore_features, 
              session_id=123)

    # --- 4. Modelleri Karşılaştırma ---
    print("Farklı regresyon modelleri karşılaştırılıyor... Bu işlem uzun sürebilir.")
    best_model = compare_models(sort='MAPE')

    # --- 5. En İyi Modeli Raporlama ---
    print(f"\n--- EN İYİ MODEL (v5 - Final) ---")
    print(best_model)

    # --- 6. Modeli Kaydetme ---
    model_save_path = '/content/drive/MyDrive/Yarisma/models/pycaret_baseline_model_v5_final'
    save_model(best_model, model_save_path)
    print(f"\nEn iyi model başarıyla şu yola kaydedildi: {model_save_path}")

    print("\nSüreç tamamlandı!")
