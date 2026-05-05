# 🚀 Partner 3 (Jules) Strategic Roadmap: Graph Neural Networks & Knowledge Graphs

## 🎯 Hedef
Yarışma skorunu (WMAE Ratio * Wcos) maksimize etmek için biyolojik ağ yapısını (Gen-Gen Etkileşimleri) ve graf tabanlı öğrenmeyi (GNN) kullanmak.

## 🧠 Neden GNN? (Stratejik Konumlandırma)

| Partner | Yaklaşım | Avantaj | Eksiklik |
|---------|----------|---------|----------|
| **Partner 1** | Klasik ML, scGPT | Geniş kapsamlı, stabil | Genler arası ilişkiyi "düz" (correlation matrix) olarak görüyor. Yapısal bilgiyi tam kullanmıyor. |
| **Partner 2** | Autoencoders | Latent space öğrenimi | Genlerin biyolojik ağ yapısını (Pathway, PPI) modele doğrudan entegre etmiyor. |
| **Partner 3 (Biz)** | **GNN / GAT** | **Genleri bir "Ağ" olarak modeller.** A geni B genini etkiliyorsa, bu bilgi graf üzerinde yayılır (Message Passing). | Daha kompleks, doğru graf yapısını kurmak kritik. |

## 📊 Metrik Odaklı Yaklaşım

Yarışma metriği iki bileşenden oluşuyor: **WMAE Ratio** ve **Wcos**.

### 1. WMAE Ratio Analizi
$$ WMAE = \sum (w_i \cdot |y_{true} - y_{pred}|) $$
- **Weights ($w_i$):** Ground truth değişim miktarı (abs) ile orantılı.
- **Anlamı:** **"Çok değişen genleri doğru bilmek zorundasın, az değişenler önemsiz."**
- **Strateji:** Loss fonksiyonumuz, sadece MSE (Ortalama Kare Hata) değil, genin varyansına göre ağırlıklandırılmış bir L1 Loss olmalı.

### 2. Weighted Cosine (Wcos) Analizi
- **Smoothstep Gating:** Küçük değişimler (noise) sıfırlanıyor. Sadece belirgin değişimlerin yönü (arttı/azaldı) önemli.
- **Strateji:** Model, sadece büyüklüğü değil, **vektörün yönünü** de öğrenmeli. Cosine Embedding Loss kullanılmalı.

## 🛣️ Yol Haritası

### Faz 1: Graf İnşası (Knowledge Graph Construction)
- **Node:** 5,127 Gen.
- **Edge:**
    1.  **PPI (Protein-Protein Interaction):** STRING veritabanından yüksek güvenilirlikli bağlar.
    2.  **Pathway Co-occurrence:** KEGG/Reactome'da aynı yolakta olan genler.
    3.  **Co-expression:** Partner 1'in bulduğu korelasyon matrisinden en yüksek %1'lik bağlar.

### Faz 2: GNN Model Mimarisi
- **Model:** Graph Attention Network (GATv2).
- **Neden GAT?** Her komşu gen eşit öneme sahip değildir. Attention mekanizması, hangi komşunun (hangi pathway'in) o anki perturbasyon için önemli olduğunu öğrenir.
- **Input:**
    - Node Features: Gene embeddings (scGPT veya Autoencoder latent vectorleri).
    - Perturbation: Hangi genin susturulduğu bilgisi (One-hot veya embedding).

### Faz 3: Custom Loss & Optimization
- Standart MSE yerine **`CombinedCompetitionLoss`** kullanılacak.
$$ Loss = \lambda_1 \cdot WMAE\_Loss + \lambda_2 \cdot (1 - Soft\_Wcos) $$
- Bu loss fonksiyonu, modelin doğrudan yarışma liderlik tablosuna oynamasını sağlar.

## 🛠️ Teknik Yığın
- **Framework:** PyTorch & PyTorch Geometric (PyG).
- **Data:** `training_cells.h5ad` (Node features için), `training_data_ground_truth_table.csv` (Edge weights ve target için).

---
**Özet:** Partner 1 veriyi temizler, Partner 2 latent feature çıkarır, **Partner 3 (Biz) bu featureları biyolojik bir beyin (Graf) içinde işleyerek kararı verir.**
