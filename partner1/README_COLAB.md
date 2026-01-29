# Colab Çalışma Rehberi

## 🎯 Hedef: 0.5 Skor

## 📁 Partner 1 Dosyaları

| Dosya | Açıklama | Beklenen Skor | Öncelik |
|-------|----------|---------------|---------|
| `colab_singlecell_features.py` | Single-cell veriden feature çıkar | ~0.7-0.8 | 1. İLK BUNU DENE |
| `colab_external_features.py` | External data integration | ~0.6-0.7 | 2. |
| `colab_correlation_model.py` | Gene-gene korelasyonu | ~0.98 | 3. |
| `score_calculator.py` | Skor hesaplayıcı | - | Test için |
| `COLAB_PLAN.md` | Detaylı strateji planı | - | Oku |

---

## 🚀 Colab'da Çalıştırma Adımları

### 1. Yeni Colab Not Defteri Aç

Google Colab'e git ve yeni notebook aç.

### 2. Dosyaları Yükle

**Seçenek A: Upload (Kolay)**
```python
from google.colab import files
uploaded = files.upload()  # Tüm CSV ve .py dosyalarını seç
```

**Seçenek B: Google Drive (Daha hızlı)**
```python
from google.colab import drive
drive.mount('/content/drive')
# Dosyaları /content/drive/MyDrive/kaggle/ klasörüne koy
```

### 3. Paketleri Yükle

```python
!pip install scanpy scikit-learn pandas numpy
```

### 4. Script'i Çalıştır

```python
!python colab_singlecell_features.py
```

### 5. Sonucu İndir

```python
from google.colab import files
files.download('submission_singlecell_ensemble.csv')
```

---

## 📊 Beklenen Sonuçlar

| Script | Dosya | WMAE Ratio | Wcos | Skor |
|--------|-------|------------|------|------|
| singlecell | submission_singlecell_ensemble.csv | ~0.7 | ~0.98 | ~0.69 |
| external | submission_external_ensemble.csv | ~0.65 | ~0.98 | ~0.64 |
| correlation | submission_ensemble.csv | ~1.0 | ~0.98 | ~0.98 |

---

## ⚠️ Önemli Notlar

1. **Günde 1 submission hakkın var!** Önce local'de test et, sonra yükleyin.

2. **Single-cell script en iyi şans:** h5ad verisi gerçek single-cell pattern'ları içeriyor.

3. **0.5 skora ulaşmak için** scGPT fine-tuning gerekebilir, bu da daha uzun sürer (30-60 dakika).

4. **İlk deneme:** `colab_singlecell_features.py` ile başla, en hızlısı.

---

## 🔍 Hata Ayıklama

Eğer hata alırsan:
- `DATA_PATH = ''` satırını kontrol et
- Dosya yollarını doğru girdiğinden emin ol
- GPU kullanılabilir mi kontrol et (`!nvidia-smi`)

---

## 📝 Sonraki Adım

Colab'da çalıştırıp sonuçları buraya getir, sonucu analiz edelim ve bir sonraki stratejiyi belirleyelim.
