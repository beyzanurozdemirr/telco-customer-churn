# Telco Customer Churn: One Dataset, Three ML Problems

**In short:** 7,043 telecom customers, studied as a classification, a regression and a clustering problem, with baselines, 5-fold cross-validation and data leakage checks.

| Task | Selected model | Test result | Baseline |
|---|---|---|---|
| Churn classification | Logistic Regression | F1 = 0.588, accuracy = 0.796 | F1 = 0, accuracy = 0.735 |
| Monthly charge regression | Linear Regression | RMSE = $1.05, R² = 0.9988 | RMSE = $30.09 |
| Customer segmentation | K-Means (k = 3) | Silhouette = 0.216 (all data, no test split) | n/a |

A small neural network was also tried on both supervised tasks. It did not clearly beat the simpler models, so the simpler ones were kept.

The rest of this page and the notebook are in Turkish.

---

## Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme

Beyza Nur Özdemir · Balıkesir Üniversitesi, Bilgisayar Mühendisliği Bölümü
BMM4111 Makine Öğrenmesi dersi, dönem ödevi

Bu depoda, Telco Customer Churn veri kümesinden hedef değiştirilerek kurulan üç makine öğrenmesi probleminin kodları bulunuyor:

| Görev | Hedef | Modeller |
|---|---|---|
| Sınıflandırma | `Churn` (müşteri ayrıldı mı?) | Baseline (en sık sınıf), Lojistik Regresyon, ANN (MLPClassifier) |
| Regresyon | `MonthlyCharges` (aylık ücret, $) | Baseline (ortalama), Doğrusal Regresyon, ANN (MLPRegressor) |
| Kümeleme | yok (gözetimsiz) | K-Means (k = 3) |

## Veri kümesi

- **Ad:** Telco Customer Churn (IBM örnek veri kümesi)
- **Kaynak (Kaggle):** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Kodun okuduğu dosya:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- **Boyut:** 7043 gözlem × 21 sütun (Kaggle'daki dosyayla aynı veri)

Veri internetten otomatik indirilir; ayrıca bir dosya yüklemeye gerek yoktur.

## Depo içeriği

```
├── telco_customer_churn.ipynb   # Tüm kod (veri tanıma, sınıflandırma, regresyon, kümeleme)
└── README.md                    # Bu dosya
```

Notebook bölümleri:

0. Kurulum, `SEED = 42`, kütüphane sürümleri
1. Veri tanıma: eksik/tekrarlı/tutarsız değer, IQR ile aykırı değer, sınıf dengesi, sızıntı kontrolü
2. Sınıflandırma: stratified bölme, Pipeline ile ön işleme, 5 katlı CV, ANN mimari/alpha denemesi, test değerlendirmesi, karmaşıklık matrisleri
3. Regresyon: bölme, 5 katlı CV, test metrikleri (MAE, MSE, RMSE, R², MAPE), gerçek-tahmin grafiği
4. Kümeleme: ölçekleme, dirsek ve silhouette ile k seçimi, PCA görünümü, küme profilleri
5. Veri sızıntısı ve deney tasarımı özeti

## Nasıl çalıştırılır?

### Google Colab (önerilen)

1. https://colab.research.google.com adresine gidin.
2. **Dosya → Not defteri aç → GitHub** sekmesine bu deponun adresini yapıştırın ve `telco_customer_churn.ipynb` dosyasını seçin.
3. **Çalışma zamanı → Tümünü çalıştır** ile hücreleri sırayla çalıştırın.

### Yerel bilgisayar

```bash
git clone https://github.com/beyzanurozdemirr/telco-customer-churn.git
cd telco-customer-churn
pip install numpy==2.4.6 pandas==2.2.3 scikit-learn==1.6.1 scipy==1.18.1 matplotlib==3.11.2 seaborn==0.13.2 jupyter
jupyter notebook telco_customer_churn.ipynb
```

Notebook baştan sona yaklaşık birkaç dakikada çalışır (GPU gerekmez). İnternet bağlantısı gereklidir (veri indirilir).

## Kullanılan sürümler

| Paket | Sürüm |
|---|---|
| Python | 3.13.18 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |

Not: Bu scikit-learn / scipy birleşiminde Lojistik Regresyon `OptimizeWarning: Unknown solver options: iprint` uyarısı verir; sonuçları etkilemez.

## Yeniden üretilebilirlik ve sızıntı önlemleri

- Tüm rastgele işlemlerde `SEED = 42`: train/test bölme, CV katlamaları, ANN başlangıç ağırlıkları, K-Means (`n_init = 10`) ve PCA.
- Bölme her zaman ön işlemeden önce yapılır; ölçekleyici ve One-Hot kodlayıcı modelle aynı `Pipeline` içindedir, bu yüzden yalnız eğitim verisinden (CV'de her katlamanın eğitim kısmından) öğrenilir.
- `TotalCharges` ≈ `tenure × MonthlyCharges` (korelasyon 0,9996) olduğu için hiçbir görevde kullanılmaz; `customerID` kullanılmaz; bir görevin hedefi diğer görevlerde özellik olarak kullanılmaz (`assert` ile kontrol edilir).
- Model, mimari ve hiperparametre seçimi yalnız eğitim kümesinde 5 katlı çapraz doğrulama ile yapılır; test kümesi yalnız son değerlendirmede bir kez kullanılır.

## Özet sonuçlar (test kümesi)

| Görev | Seçilen model | Sonuç |
|---|---|---|
| Sınıflandırma | Lojistik Regresyon | F1 (Yes) = 0,588, Accuracy = 0,796 (baseline F1 = 0) |
| Regresyon | Doğrusal Regresyon | RMSE = 1,05 $, R² = 0,9988 (baseline RMSE = 30,09 $) |
| Kümeleme | K-Means, k = 3 | Silhouette = 0,216; üç müşteri segmenti |

Ayrıntılı yorumlar el yazısı raporda yer almaktadır.
