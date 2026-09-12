# 1. Hafif ve kararlı Python taban imajı kullan
FROM python:3.11-slim

# 2. Çalışma dizinini ayarla
WORKDIR /app

# 3. Bağımlılık listesini kopyala ve kütüphaneleri yükle
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Proje dosyalarını ve eğitilmiş modelleri konteynıra kopyala
COPY app.py .
COPY model.pkl .
COPY encoders.pkl .
COPY feature_names.pkl .

# 5. FastAPI servisini dışarıya açacağımız port
EXPOSE 8000

# 6. Uygulamayı başlatacak varsayılan komut
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
