import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# 1. Veriyi Oku
df = pd.read_csv('telco.csv')

# 2. Gereksiz sütunları düşür
drop_cols = [
    'Customer ID', 'Country', 'State', 'City', 'Zip Code', 'Latitude', 'Longitude',
    'Quarter', 'Churn Category', 'Churn Reason', 'Customer Status', 'Churn Score'
]
df = df.drop(columns=drop_cols)

# 3. Eksik değerleri doldur
df['Offer'] = df['Offer'].fillna('None')
df['Internet Type'] = df['Internet Type'].fillna('None')

# 4. Target tanımlama
df['Target'] = df['Churn Label'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
df = df.drop(columns=['Churn Label'])

# 5. Label Encoding (Encoder'ları saklayarak)
encoders = {}
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# 6. X ve y ayırımı
X = df.drop(columns=['Target'])
y = df['Target']

# 7. Train / Test Ayrımı
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 8. Model Eğitimi
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 9. Modeli ve Encoders'ı Diske Kaydet
joblib.dump(model, 'model.pkl')
joblib.dump(encoders, 'encoders.pkl')
joblib.dump(X.columns.tolist(), 'feature_names.pkl')

print("Model ve dönüştürücüler başarıyla kaydedildi: model.pkl, encoders.pkl")