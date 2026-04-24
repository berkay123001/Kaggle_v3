# Real Estate Demand Prediction (Kaggle Top 11.3%)

Bu proje, gayrimenkul piyasalarındaki sektör bazlı işlem hacmini tahmin etmek için uçtan uca (end-to-end) bir makine öğrenmesi boru hattı (pipeline) sunar. Yarışmada **777 takım arasından 88. sıraya (%11.3)** yerleşmemi sağlayan süreç, saf model gücünden ziyade verideki anomalileri çözen mimari kararlara dayanmaktadır.

## 📊 Başarı Metrikleri
*   **Benim Skorum:** 0.39564 (Public LB)
*   **Birinci Skoru:** 0.52134
*   **Sıralama:** 88 / 777 (Top 11.3%)
*   **Fark:** Liderle aramdaki %12'lik makas, kısıtlı donanım kaynaklarıyla (CPU-only) yapılan yoğun öznitelik mühendisliği ve post-process optimizasyonlarıyla daraltılmıştır.

## 🧠 Mantık Akışı ve Mühendislik Kararları

### 1. Stratejik İlk Adım: Hurdle Model (Hibrit Yaklaşım)
Verideki en büyük sorun **Zero-Inflation** (birçok ayda hiç işlem olmaması) idi. Standart regresyon modelleri bu 0'ları tahmin ederken "ortalama" hatasına düşüyordu. Bunu aşmak için sistemi ikiye böldüm:
*   **Sınıflandırıcı (Classifier):** Önce "Bu ay işlem olacak mı?" sorusuna yanıt arandı. (`src/8a_classification_model.py`)
*   **Regresör (Regressor):** Sadece işlem olması muhtemel (1 dönen) veriler için hacim tahmini yapıldı.
*   *Sonuç:* Bu "Hurdle" yaklaşımı (`src/9_combined_hurdle_model.py`), gürültüyü (noise) temizleyerek MAE skorunu doğrudan stabilize etti.

### 2. Öznitelik Mühendisliği (Feature Engineering)
Modelin başarısını belirleyen 3 ana sinyal grubu oluşturuldu:
*   **Makro Göstergeler (Time-Safe):** Gelecek bilgisinin sızmasını (data leakage) önlemek için verilerin "Geçen Yılın Aynı Ayı" (Prev-Year) versiyonları kullanıldı.
*   **Dijital Ayak İzleri:** Şehir bazlı arama endeksleri (`city_search_index`) ile potansiyel talebin öncü sinyalleri modele eklendi.
*   **Sektörel POI (Point of Interest):** İlgili sektördeki dükkan sayıları ve rant referansları statik özellikler olarak sisteme beslendi.

### 3. v1'den v21-Light'a: İteratif Gelişim
Yarışmanın en öğretici kısmı, v21 versiyonuna kadar süren iterasyonlardı:
*   **Hata:** v21'de yeni özellikler eklenmesine rağmen skorun düşmesi.
*   **Teşhis:** Eğitim (Train) ve Test şemalarındaki prefix uyumsuzlukları ve modelin yeni eklenen sütunları "hiç görmemiş" olması (retrain eksikliği).
*   **Çözüm:** `configs/additional_features_config_v21_light.json` ile şema standartlaştırıldı ve boru hattı (pipeline) yeniden hizalandı.

### 4. Post-Process: ZeroGuard & Sektörel Kalibrasyon
Tahminler üretildikten sonra saf haliyle bırakılmadı:
*   **ZeroGuard (ZG):** Modelin ürettiği negatif değerler veya mantıksız sıçramalar (spikes) otomatik olarak güvenli banda çekildi.
*   **Sektörel Ağırlıklandırma:** Ticari ve konut sektörlerinin farklı "drift" oranlarına sahip olduğu fark edilerek, sektör bazlı ince ayar (calibration) uygulandı.

## 🛠️ Teknik Yığın (Tech Stack)
*   **Frameworks:** PyCaret, LightGBM, CatBoost, XGBoost.
*   **Architecture:** Hybrid Hurdle Model (Classifier + Regressor).
*   **Configuration:** JSON-based feature and calibration management.
*   **Tools:** Python, Pandas, Scikit-learn.

## 📂 Proje Yapısı
*   `src/`: Temel modelleme ve çıkarım (inference) kodları.
*   `configs/`: Sektörel kalibrasyon ve öznitelik yapılandırmaları.
*   `docs/`: Teknik strateji belgeleri ve analiz raporları.

---
*Not: Bu çalışma, yüksek hesaplama gücü (GPU) yerine, verimli öznitelik mühendisliği ve mimari optimizasyonlarla elde edilen bir başarıdır.*
