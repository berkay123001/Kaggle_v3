# Colab Strateji Planı - Target Score: 0.5

## Durum Analizi

| Metrik | Değer | Hedef |
|--------|-------|-------|
| Beklenen Skorumuz | ~0.983 | 0.5 |
| WMAE Ratio | 1.000 | < 0.5 |
| Weighted Cosine | 0.983 | > 0.95 |

**Sorun:** Basit modellerle (mean, median, correlation) WMAE Ratio < 1.0 yapılamıyor.

---

## Neden 0.5 Skor Zor?

```
WMAE Ratio = WMAE(model) / WMAE(baseline)

Bizim model: Training mean'i kopyalıyoruz
→ WMAE(model) ≈ WMAE(baseline)
→ WMAE Ratio ≈ 1.0
→ Score ≈ 1.0 × 0.98 = 0.98 ❌

0.5 skor için:
→ WMAE Ratio ≈ 0.5 lazım
→ Yani WMAE'miz %50 daha iyi olmalı!
```

---

## Strateji 1: External Data (Pathways, PPI Networks)

**Fikir:** Genler arası ilişkileri external kaynaklardan öğren

### Adımlar
1. **Pathway databases** indir:
   - KEGG pathways
   - Reactome
   - GO Biological Process

2. **Protein-Protein Interaction (PPI) networks:**
   - STRING database
   - BioGRID

3. **Gene regulation:**
   - TRANSFAC (transcription factors)
   - miRNA-target relationships

4. **Kullanım:**
   - Eğer Gen A ve Gen B aynı pathway'deyse → A'nın delta'sını B için kullan
   - PPI skoru yüksek olan genlerin benzer tepki vermesini bekle

### Colab Kod Şablonu
```python
# 1. External data yükle
kegg_pathways = load_kegg()
string_ppi = load_string_scores()

# 2. Gene-gene similarity matrisi oluştur
gene_similarity = np.zeros((n_genes, n_genes))
for i, g1 in enumerate(genes):
    for j, g2 in enumerate(genes):
        # Pathway overlap
        pathway_sim = len(kegg_pathways[g1] & kegg_pathways[g2])
        # PPI score
        ppi_score = string_ppi.get((g1, g2), 0)
        gene_similarity[i,j] = pathway_sim + ppi_score

# 3. Her gen için, benzer genlerin weighted average'ını al
predictions = []
for i in range(n_genes):
    similar_genes = np.argsort(gene_similarity[i])[-20:]
    weights = gene_similarity[i, similar_genes]
    pred = np.sum(weights * training_delta[similar_genes]) / weights.sum()
    predictions.append(pred)
```

---

## Strateji 2: Single-Cell Veriden Feature Extraction

**Fikir:** h5ad dosyasındaki 17,882 hücreyi kullanarak gen ko-expression pattern'ları öğren

### Adımlar
1. **h5ad yükle** (Colab'da RAM yeterli)
2. **Her gen için hücrelerdeki expression pattern'ını çıkar**
3. **Benzer pattern'a sahip genleri bul**
4. **Delta prediction için bu benzerliği kullan**

### Colab Kod Şablonu
```python
import scanpy as sc

# 1. h5ad yükle
adata = sc.read_h5ad('training_cells.h5ad')

# 2. Normalize ve PCA
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, n_comps=50)

# 3. Gene clustering (benzer expression pattern'lar)
from sklearn.cluster import KMeans
gene_pcs = adata.varm['PCs']  # Genlerin PC uzayında temsili
kmeans = KMeans(n_clusters=50)
gene_clusters = kmeans.fit_predict(gene_pcs)

# 4. Her cluster için ortalama delta hesapla
cluster_delta = {}
for cluster_id in range(50):
    genes_in_cluster = genes[gene_clusters == cluster_id]
    cluster_delta[cluster_id] = training_delta[genes_in_cluster].mean()

# 5. Prediction: her gen için kendi cluster'ının ortalamasını kullan
predictions = np.array([cluster_delta[gene_clusters[i]] for i in range(n_genes)])
```

---

## Strateji 3: scGPT Fine-Tuning

**Fikir:** Pre-trained foundation model'i fine-tune et

### Adımlar
1. **scGPT yükle** (pre-trained)
2. **Training data ile fine-tune et**
3. **Validation perturbationları için predict et**

### Colab Kod Şablonu
```python
# !pip install scgpt

from scgpt import scGPT

# 1. Pre-trained model yükle
model = scGPT.from_pretrained('scGPT')

# 2. Training cells ile fine-tune
adata = sc.read_h5ad('training_cells.h5ad')
model.fine_tune(
    adata,
    perturbation_key='perturbation',
    expression_key='X',
    epochs=10
)

# 3. Validation perts için predict
# (Model, hangi genin knockdown edildiğini bilirse tahmin yapabilir)
predictions = model.predict(validation_perturbations)
```

---

## Strateji 4: Hybrid Ensemble

**Fikir:** Tüm stratejileri birleştir

### Adımlar
1. **Basit baseline:** Mean delta
2. **Correlation-based:** Gene-gene correlation smoothing
3. **Pathway-based:** External pathway similarity
4. **Single-cell based:** Co-expression clusters
5. **scGPT:** Foundation model predictions

### Ensemble Kod
```python
predictions = {
    'baseline': mean_delta,
    'correlation': correlation_smoothed,
    'pathway': pathway_based,
    'coexpression': coexpression_based,
    'scgpt': scgpt_predictions
}

# Weight optimization (training set üzerinde)
weights = optimize_weights(predictions, ground_truth)

# Final prediction
final_pred = sum(weights[k] * predictions[k] for k in predictions)
```

---

## Önerilen Colab Çalışma Sırası

### Aşama 1: Single-Cell Feature Extraction (Önce bunu dene)
- **Dosya:** `colab_singlecell_features.py`
- **Süre:** ~10 dakika
- **Beklenen Skor:** ~0.7-0.8
- **Kaynak:** Sadece h5ad + training_means

### Aşama 2: External Data Integration
- **Dosya:** `colab_external_features.py`
- **Süre:** ~15 dakika
- **Beklenen Skor:** ~0.6-0.7
- **Kaynak:** KEGG, STRING database API

### Aşama 3: scGPT Fine-Tuning
- **Dosya:** `colab_scgpt_finetune.py`
- **Süre:** ~30-60 dakika
- **Beklenen Skor:** ~0.5-0.6
- **Kaynak:** scGPT library

### Aşama 4: Ensemble
- **Dosya:** `colab_ensemble.py`
- **Süre:** ~5 dakika
- **Beklenen Skor:** ~0.4-0.5
- **Kaynak:** Tüm üstteki modellerin prediction'ları

---

## Hangisini Önce Dene?

| Strateji | Kolaylık | Beklenen Skor | Süre |
|----------|----------|---------------|------|
| Single-Cell Features | ⭐⭐ | 0.7-0.8 | 10 dk |
| External Data | ⭐⭐⭐ | 0.6-0.7 | 15 dk |
| scGPT | ⭐⭐⭐⭐ | 0.5-0.6 | 30-60 dk |
| Ensemble | ⭐ | 0.4-0.5 | 5 dk |

**Önerim:** Önce **Single-Cell Features** ile başla. En kolayı ve h5ad zaten elimizde.

Sana hangisini yazayım?
