
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

st.title("Prediksi Kelulusan Tepat Waktu Mahasiswa")

st.write("Menggunakan Algoritma Random Forest")


df = pd.read_excel("dataset_prediksi_kelulusan.xlsx")


df.to_csv(
    "dataset_prediksi_kelulusan.csv",
    index=False
)

st.subheader("Dataset")

st.dataframe(df)


le = LabelEncoder()

df['Status_Skripsi'] = le.fit_transform(
    df['Status_Skripsi']
)

df['Keaktifan_Organisasi'] = le.fit_transform(
    df['Keaktifan_Organisasi']
)

df['Penerima_Beasiswa'] = le.fit_transform(
    df['Penerima_Beasiswa']
)


X = df.drop(['Ontime', 'NIM', 'Bulan_Lulus'], axis=1)

y = df['Ontime']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

st.subheader("Akurasi Model")

st.success(f"Akurasi : {accuracy:.2f}")

st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax
)

plt.title("Confusion Matrix")

st.pyplot(fig)

st.subheader("Feature Importance")

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance = importance.sort_values()

fig2, ax2 = plt.subplots(figsize=(8,6))

importance.plot(
    kind='barh',
    ax=ax2
)

plt.title("Feature Importance")

st.pyplot(fig2)

st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df)



st.subheader("Daftar Mahasiswa Berisiko")

# prediksi seluruh data
prediksi_semua = model.predict(X)

# probabilitas prediksi
probabilitas = model.predict_proba(X)

# ambil probabilitas kelas 0
risiko = probabilitas[:,0]

# salin dataframe asli
hasil_df = df.copy()

# tambahkan hasil prediksi
hasil_df['Prediksi'] = prediksi_semua

# tambahkan tingkat risiko
hasil_df['Risiko_Terlambat'] = risiko

# filter mahasiswa berisiko
mahasiswa_berisiko = hasil_df[
    hasil_df['Prediksi'] == 0
]

# urutkan berdasarkan risiko tertinggi
mahasiswa_berisiko = mahasiswa_berisiko.sort_values(
    by='Risiko_Terlambat',
    ascending=False
)

# tampilkan data
st.dataframe(
    mahasiswa_berisiko[
        [
            'NIM',
            'IPK',
            'Jumlah_MK_Gagal',
            'Status_Skripsi',
            'Jumlah_Bimbingan',
            'Risiko_Terlambat'
        ]
    ]
)


jumlah_risiko = len(mahasiswa_berisiko)

st.error(
    f"Jumlah Mahasiswa Berisiko: {jumlah_risiko}"
)