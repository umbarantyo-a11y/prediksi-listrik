import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Prediksi Listrik", page_icon="⚡", layout="wide")

st.title("⚡ Web Prediksi Pemakaian Listrik")
st.write("Geser slider di kiri, lalu klik tombol prediksi. Model Machine Learning akan menebak pemakaian listrikmu!")
st.success("✅ Model berhasil dilatih!")

# Data latihan sederhana
np.random.seed(42)
jam_data = np.random.randint(0, 24, 200)
suhu_data = np.random.uniform(20, 35, 200)
lembab_data = np.random.uniform(30, 90, 200)
listrik = 50 + jam_data*1.5 + suhu_data*2 + lembab_data*0.3 + np.random.normal(0, 10, 200)

X = pd.DataFrame({"Jam": jam_data, "Suhu": suhu_data, "Kelembapan": lembab_data})
model = LinearRegression().fit(X, listrik)

kiri, kanan = st.columns(2)

with kiri:
    st.subheader("🎛️ Atur Kondisi")
    jam = st.slider("Jam berapa sekarang?", 0, 23, 14)
    suhu = st.slider("Suhu ruangan (°C)", 20, 35, 22)
    kelembapan = st.slider("Kelembapan (%)", 30, 90, 40)
    tombol = st.button("🔮 PREDIKSI SEKARANG", use_container_width=True)

with kanan:
    st.subheader("📊 Grafik Pemakaian per Jam")
    grafik = pd.DataFrame({"Jam": range(24)})
    grafik["Prediksi (Wh)"] = model.predict(pd.DataFrame({
        "Jam": range(24), "Suhu": [suhu]*24, "Kelembapan": [kelembapan]*24
    }))
    st.line_chart(grafik.set_index("Jam"))

if tombol:
    hasil = model.predict([[jam, suhu, kelembapan]])[0]
    st.divider()
    st.metric(label="Hasil Prediksi Pemakaian Listrik", value=f"{hasil:.2f} Wh")
    if hasil > 130:
        st.error("🔴 Boros! Pemakaian di atas rata-rata.")
    elif hasil > 90:
        st.warning("🟡 Normal. Pemakaian standar.")
    else:
        st.success("🟢 Hemat! Pemakaian rendah, bagus!")
    st.balloons()