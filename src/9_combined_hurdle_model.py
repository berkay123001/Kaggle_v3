#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Komple Hurdle Model - Classification + İyileştirilmiş Regression
Stage 1: Transaction var mı yok mu?
Stage 2: Varsa ne kadar?
"""

import pandas as pd
import numpy as np
from pycaret.classification import *
from pycaret.regression import *
import re

print("🚀 HURDLE MODEL PIPELINE")
print("="*40)

# --- 1. Modelleri Yükle ---
print("📂 Modeller yükleniyor...")

try:
    clf_model = load_model('models/classification_hurdle_model_v1')
    print("✅ Classification model yüklendi")
except Exception as e:
    print(f"❌ Classification model hatası: {e}")
    exit(1)

try:
    reg_model = load_model('models/improved_regression_v1') 
    print("✅ İyileştirilmiş regression model yüklendi")
except Exception as e:
    print(f"❌ Regression model hatası: {e}")
    exit(1)

# --- 2. Test Verisi Hazırla ---
print("\n📊 Test verisi hazırlanıyor...")
df = pd.read_csv('processed_data/final_dataset_for_training.csv')

# Sütun temizleme
df.columns = [re.sub(r'[^A-Za-z0-9_]+', '', col) for col in df.columns]

# Test verisi (2024)
test_data = df[df['year'] >= 2024].copy()
print(f"Test veri boyutu: {test_data.shape}")

# --- 3. Stage 1: Classification (Transaction var mı?) ---
print("\n🎯 STAGE 1: Classification tahminleri...")

# Binary target oluştur
test_data['is_sale'] = (test_data['amount_new_house_transactions_log'] > 0).astype(int)

# Classification tahmin
clf_predictions = predict_model(clf_model, data=test_data)

# Prediction sütunları bul
pred_col = 'prediction_label'
prob_cols = [col for col in clf_predictions.columns if 'score' in col and '1' in col]

if len(prob_cols) > 0:
    prob_col = prob_cols[0]
    print(f"✅ Probability sütunu: {prob_col}")
else:
    print("⚠️ Probability sütunu bulunamadı, sadece label kullanılacak")
    prob_col = None

# Classification sonuçları
predicted_positive = (clf_predictions[pred_col] == 1).sum()
actual_positive = (clf_predictions['is_sale'] == 1).sum()

print(f"Stage 1 Sonuçları:")
print(f"   Gerçekte transaction olan: {actual_positive}")
print(f"   Model'in VAR dediği: {predicted_positive}")

# --- 4. Stage 2: Regression (Ne kadar transaction?) ---
print(f"\n🎯 STAGE 2: Regression tahminleri...")

# Sadece pozitif tahmin edilenler
positive_mask = clf_predictions[pred_col] == 1
positive_samples = clf_predictions[positive_mask].copy()

print(f"Regression için örnek sayısı: {len(positive_samples)}")

if len(positive_samples) > 0:
    # Regression tahmin (sadece pozitif örneklerde)
    reg_predictions = predict_model(reg_model, data=positive_samples)
    
    print("✅ Regression tahminleri tamamlandı")
    
    # --- 5. Kombinasyon ---
    print(f"\n🔄 HURDLE MODEL KOMBİNASYONU")
    print("="*35)
    
    # Tüm test verisi için final predictions
    final_predictions = clf_predictions[['year', 'quarter']].copy()
    final_predictions['actual_amount_log'] = clf_predictions['amount_new_house_transactions_log'] 
    final_predictions['actual_amount_orig'] = np.expm1(clf_predictions['amount_new_house_transactions_log'])
    
    # Stage 1 results
    final_predictions['stage1_prediction'] = clf_predictions[pred_col]
    if prob_col:
        final_predictions['stage1_probability'] = clf_predictions[prob_col]
    
    # Stage 2 results (sadece pozitif tahmin edilenler için)
    final_predictions['stage2_prediction_log'] = 0.0  # Default: sıfır
    final_predictions['final_prediction_log'] = 0.0
    final_predictions['final_prediction_orig'] = 0.0
    
    # Pozitif tahmin edilenler için regression değerlerini ata
    if len(positive_samples) > 0:
        # Index'leri match et
        positive_indices = positive_samples.index
        reg_values = reg_predictions['prediction_label']
        
        # Index alignment için iloc kullan
        for idx in positive_indices:
            if idx in reg_values.index:
                final_predictions.loc[idx, 'stage2_prediction_log'] = reg_values.loc[idx]
                final_predictions.loc[idx, 'final_prediction_log'] = reg_values.loc[idx]
                final_predictions.loc[idx, 'final_prediction_orig'] = np.expm1(reg_values.loc[idx])
    
    # --- 6. Performance Evaluation ---
    print(f"\n📈 HURDLE MODEL PERFORMANS")
    print("="*30)
    
    # Sadece gerçekte pozitif olanları al (evaluation için)
    actual_positive_mask = final_predictions['actual_amount_log'] > 0
    eval_data = final_predictions[actual_positive_mask].copy()
    
    if len(eval_data) > 0:
        y_true = eval_data['actual_amount_orig']
        y_pred = eval_data['final_prediction_orig']
        
        # Metrikler hesapla
        from sklearn.metrics import mean_absolute_error, r2_score
        
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # MAPE (sadece pozitif gerçek değerler için)
        mask = y_true > 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            leaderboard_score = 1 - mape/100
            
            print(f"Hurdle Model Performance (sadece pozitif gerçek değerlerde):")
            print(f"   MAE: {mae:,.0f}")
            print(f"   R²: {r2:.4f} ({r2:.1%})")
            print(f"   MAPE: {mape:.2f}%")
            print(f"   Leaderboard Score: {leaderboard_score:.4f}")
    
    # --- 7. Sonuçları Kaydet ---
    print(f"\n💾 SONUÇLARI KAYDETME")
    print("="*25)
    
    # CSV'ye kaydet
    output_path = 'hurdle_model_predictions.csv'
    final_predictions.to_csv(output_path, index=False)
    
    print(f"✅ Hurdle model sonuçları kaydedildi: {output_path}")
    print(f"   Toplam örnek: {len(final_predictions)}")
    print(f"   Pozitif tahmin: {predicted_positive}")
    print(f"   Sıfır tahmin: {len(final_predictions) - predicted_positive}")
    
    # Özet istatistikler
    print(f"\n📊 ÖZET İSTATİSTİKLER")
    print("="*25)
    
    total_predictions = len(final_predictions)
    zero_predictions = (final_predictions['final_prediction_orig'] == 0).sum()
    nonzero_predictions = (final_predictions['final_prediction_orig'] > 0).sum()
    
    print(f"Toplam tahmin: {total_predictions}")
    print(f"Sıfır tahmin: {zero_predictions} ({zero_predictions/total_predictions:.1%})")
    print(f"Pozitif tahmin: {nonzero_predictions} ({nonzero_predictions/total_predictions:.1%})")
    
    if nonzero_predictions > 0:
        nonzero_stats = final_predictions[final_predictions['final_prediction_orig'] > 0]['final_prediction_orig']
        print(f"\nPozitif tahminler:")
        print(f"   Min: {nonzero_stats.min():,.0f}")
        print(f"   Median: {nonzero_stats.median():,.0f}")
        print(f"   Max: {nonzero_stats.max():,.0f}")
        print(f"   Ortalama: {nonzero_stats.mean():,.0f}")
    
else:
    print("❌ Hiç pozitif tahmin yok - regression stage çalışmadı!")

print(f"\n🎉 HURDLE MODEL PIPELINE TAMAMLANDI!")
print(f"📄 Sonuçlar: hurdle_model_predictions.csv")