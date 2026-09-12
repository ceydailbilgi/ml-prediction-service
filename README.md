#  End-to-End ML Prediction Service (Telco Churn)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED?style=flat&logo=docker&logoColor=white)

Bu proje, müşteri kaybını (Customer Churn) yüksek başarım oranıyla tahmin eden uçtan uca bir Makine Öğrenimi (ML) tahmin servisidir. Eğitilen model bir **FastAPI** RESTful API servisi ile dış dünyaya sunulmuş ve **Docker** ile konteynırlanmaya hazır hale getirilmiştir.

---

##  Proje Özellikleri

* **Veri Ön İşleme & Temizleme:** Eksik değerlerin (null values) doldurulması ve kategorik değişkenlerin `LabelEncoder` ile sayısal formata dönüştürülmesi.
* **Makine Öğrenimi Modeli:** `RandomForestClassifier` algoritması kullanılarak eğitilmiş ve test seti üzerinde yüksek başarım elde edilmiştir.
* **Model Serialization:** Model, encoder yapısı ve feature listesi `joblib` kullanılarak diske kaydedilmiştir.
* **REST API:** FastAPI framework'ü kullanılarak düşük gecikmeli, yüksek performanslı bir `/predict` endpoint'i yazılmıştır.
* **Konteynırlama:** Uygulama `Dockerfile` ile paketlenmiş olup her platformda bağımsız çalışabilir yapıdadır.

---

##  Model Başarımı ve Metrikler

Model, **Telco Customer Churn** veri seti üzerinde test edilmiş ve aşağıdaki metrikler elde edilmiştir:

| Metrik | Skor |
| :--- | :--- |
| **Accuracy** | **%96** |
| **ROC-AUC Score** | **0.9873** |
| **Precision (Class 1 - Churn)** | **0.97** |
| **Recall (Class 1 - Churn)** | **0.86** |
| **F1-Score (Class 1 - Churn)** | **0.91** |

---

##  Kurulum ve Çalıştırma

### 1. Yerel Ortamda Çalıştırma

Gerekli bağımlılıkları yükleyin:
```bash
pip install -r requirements.txt