# Proje Genel Bakış ve Strateji (v21_light vs v5)

Bu belge, yarışmanın hedefini, elimizdeki veri/özellik setini, v5 ile v21_light farklarını ve neden v21_light sonuçlarının şu an düşük çıktığını sade ve bütüncül şekilde açıklar. Ayrıca bundan sonra nasıl ilerleyeceğimizi özetler.

## 1) Ne tahmin ediyoruz? Yarışma bize ne veriyor?

- **Hedef (target):** `amount_new_house_transactions` — her sektör ("sector X") ve ay için "yeni konut işlem tutarı" tahmini.
- **Eğitim veri seti (panel):** `data/processed/final_dataset_for_training_v21_light.csv` (ve zenginleştirilmiş sürümü `..._v2.csv`). Sektör x ay paneli; hedef ve türetilmiş özellikler içerir.
- **Test tabanı:** `data/raw/test.csv`. Sadece `id` verir (ör. `2024 Aug sector 35`). `src/42_build_features_any.py` bu `id`'yi `sector`, `year`, `month_num` alanlarına ayırır ve test için özellikleri bu anahtarla türetir/birleştirir.
- **Gönderim (submission):** `id, new_house_transaction_amount` kolonlu CSV. `src/45_generate_submission.py` modeli yükler, test özelliklerini eğitim X şemasıyla hizalar ve tahmini üretir.

## 2) v5 nedir ve neden 0.395 civarında?

- **v5 Pipeline Özeti:** Daha zengin/olgun bir özellik seti, güçlü ağaç tabanlı modeller ve iyi ayarlanmış postprocess içerir.
  - Kaynaklar (örnekler):
    - `sector_POI` (sektör statik): dükkan sayıları, fiyat/rant referansları vb.
    - `city_search_index_monthly` (month_static; `csi__*`): şehir arama endeksi.
    - `city_indexes_monthly_prevyear` (month_static; `cidx_prev__*`): aylık makro göstergelerin güvenli (previous-year) versiyonu.
    - `land_transactions` ve `..._nearby_sectors` (sector_month): lag/rolling ile momentum sinyali.
  - **Postprocess:** ZeroGuard (spike/negatif kırpma) + sektör kalibrasyonu (opsiyonel). Örnek: `submissions/main_v5_submission_zg_calib_micro_best_pp.csv` ≈ 0.39564.

v5’in **başarısı**, öz nitelikler ile model kapasitesinin dengeli ve drift koşullarında da tutarlı olmasından geliyor. Offline tanıda da v5’in tahminleri geçmiş ankora (lag1 log) göre daha stabil ve tutarlı.

## 3) v21_light nedir? Neden daha düşük?

- **Amaç:** Daha hafif ve hızlı bir varyant. Zaman-güvenli (time-safe) kalıp, basitleştirilmiş lag/rolling ve daha az kaynakla hızlı iterasyon yapmayı hedefliyordu. Ayrıca ek CSV’leri modüler olarak ekleyebilmek için iskelet (config + builder) sağlıyor.
- **Neden düşük?**
  - Başlangıçta **test şeması ile eğitim şeması tam uyuşmadı**: `csi__/cidx_prev__` prefix eksikleri, `sector_POI` set farklılığı, ileri ayların (month_static) 0/NaN kalması.
  - Bu sorunları düzelttik ancak mevcut v21_light **eski şemayla eğitildiği için yeni eklenen/iyileştirilen özellikleri kullanmıyor**. `src/45_generate_submission.py` test X’i eğitimdeki X kolonlarına birebir indiriyor ve sıralıyor; eğitimde olmayan ek kolonlar tahminde kullanılmıyor.
  - **Kapasite farkı:** v21_light (lag pencereleri/rolling ve/veya model gücü) v5’e göre daha sınırlı; drift ortamında sinyal gücünü kaybetmesi daha kolay.

Sonuç: Şemayı testte düzelttik, ama **modelin bu bilgiyi kullanabilmesi için yeniden eğitim (retrain)** gerekiyor.

## 4) Testte neden bazen daha az/uyumsuz özellik vardı?

- **Prefix/isim uyumsuzlukları:** Eğitimde `csi__*` ve `cidx_prev__*` ile eğitilen model, testte prefix’ler eksik olunca beklenen kolonları bulamıyor. Düzelttik: `configs/additional_features_config_v21_light.json` içinde prefix’ler geri getirildi.
- **`sector_POI` seti:** Eğitimde kullanılan alt-küme ve isimlerle birebir eşleştirildi; `prefix: "poi"` ile standartlaştırıldı.
- **month_static ileri aylar:** Kaynaklar 2024-08 sonrası yoksa testte 0/NaN kalıyordu; `42_build_features_any.py` içinde sektör bazında **forward-fill** ile düzeltildi.
- **Eğitimdeki log/lag/rolling adları:** Testte eğitimdeki adlarla birebir türetilmesi için fonksiyon dinamik hale getirildi (hangi `*_log_lag*` ve `*_log_rolling_mean*` varsa onları üret).

> Tüm bu düzeltmeler, TEST tarafını EĞİTİM şemasıyla hizalıyor; fakat **mevcut v21_light modeli eski şemayla eğitildiği için bu iyileştirmelerden yararlanamıyor**. O yüzden retrain gerekli.

## 5) ZeroGuard (ZG) fark yaratır mı?

- ZG **modelin özünü değiştirmez**; sadece tahminleri güvenli bir banda çeker (negatifleri sıfırla, aşırı spike’ları baskıla). Eğer modelin sinyali zayıfsa ZG tek başına yüksek LB getirmez.
- v5’in güçlü performansında ZG yardımcıdır; ama asıl farkı özellik + model kapasitesi yaratır. v21_light’ta önce bu ikisini iyileştirmek gerekir.

## 6) Neden “light” yaptık? Neden daha fazla CSV’yi anlamlı birleştirmiyoruz?

- “Light”, hızlı deneme ve zaman-güvenli mimariyi netleştirmek için; fakat yol haritası, **ek CSV’leri `configs/additional_features_config_*.json` ve `src/41_build_additional_features.py`/`src/42_build_features_any.py` üzerinden ekleyerek** v5’e yaklaşmak (hatta üzerine çıkmak).
- Bunu **doğru yapmak için** iki koşul var:
  1) Eğitim ve test şeması birebir hizalı olmalı (prefix/isim/lag-rolling adı/FF gibi detaylar). → Bunu testte düzelttik.
  2) Model, bu yeni şemayla **yeniden eğitilmeli** (yoksa yeni kolonlar kullanılmaz). → Şimdi retrain zamanı.

## 7) Şu an hangi dosyalar kritik?

- **Konfig:** `configs/additional_features_config_v21_light.json`
- **Özellik inşa:** `src/42_build_features_any.py` (test), `src/41_build_additional_features.py` (eğitim zenginleştirme)
- **Submission üretimi:** `src/45_generate_submission.py`
- **Offline tanı:** `src/46_offline_eval_submission.py`
- **Veri:**
  - Eğitim (zengin): `data/processed/final_dataset_for_training_v21_light_v2.csv` (379 sütun)
  - Test (zengin): `data/processed/test_enriched_v21_light.csv`

## 8) Yol Haritası (Net Plan)

- **A) v5’i ana plan olarak koru**
  - Bir sonraki pencerede v5 tabanlı üçleme (raw, zg_auto, zg_tuned) hazır.

- **B) v21_light’ı gerçekten güçlendir**
  1) `..._v21_light_v2.csv` ile **retrain + 2024 backtest** (time-series CV). En iyi 2–3 modeli blend/stack ve finalize.
  2) **Ablation:** testte all-NaN/sık NaN olan veya zayıf sinyalli kolonları kapatıp tekrar backtest; month_static FF etkisini ölç.
  3) **Postprocess tuning:** ZG eşiği ve sektör kalibrasyon parametrelerini backtest’e göre optimize et.
  4) Sonraki pencerede v21_light (retrained) üçlemesini v5 ile birlikte gönder; offline en iyi olanı öncele.

## 9) Kısa SSS

- **S: “Yeni özellik ekledikçe niye düzelmedi?”**  
  **C:** Mevcut v21_light modeli o yeni sütunlarla **eğitilmedi**. Submission sırasında test X **eğitim X’e sıkı hizalandığı** için eklenen sütunlar modeli etkilemez. Retrain şart.

- **S: “v5 neden yüksek, v21_light neden düşük?”**  
  **C:** v5’in **özellik seti + kapasitesi** daha güçlü ve drift’e daha dayanıklı. v21_light başlangıçta hafif ve şema uyumsuzlukları yaşadı; düzeltilse de **yeniden eğitim olmadan** fayda görülmüyor.

- **S: “ZeroGuard tek başına kurtarır mı?”**  
  **C:** Hayır. ZG tahminleri güvenli banda çeker ama sinyal gücünü artırmaz. Asıl iş model/özellik tarafında.

---

Bu belgeyle beraber; sorularına yanıt veren tek satırlık özet:  
- “Ne tahmin ediyoruz?” Sektör x ay “yeni konut işlem tutarı” (amount).  
- “v5 farkı ne?” Zengin özellik + kapasite + iyi postprocess → tutarlı ve güçlü skor (~0.395).  
- “v21_light neden düşük?” Şema uyumsuzlukları + hafif model; testteki düzeltmelerden faydalanması için **retrain** şart.  
- “Nereye gidiyoruz?” v5’i koruyup, v21_light’ı v2 şemasıyla **yeniden eğiterek** ve **ablation + postprocess tuning** ile güçlendirmeye.
