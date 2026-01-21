import streamlit as st
import pandas as pd
import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

reg_model = joblib.load(os.path.join(BASE_DIR, "rf_price_regressor.pkl"))
clf_model = joblib.load(os.path.join(BASE_DIR, "rf_price_classifier.pkl"))
encoder = joblib.load(os.path.join(BASE_DIR, "class_encoder.pkl"))


st.set_page_config(page_title="Laptop Price Recommendation 2026")

st.title("💻 Laptop Price Recommendation System 2026")

st.sidebar.header("Input Spesifikasi Laptop")

brand = st.sidebar.selectbox("Brand", ["ASUS", "HP", "Lenovo", "Acer"])
processor = st.sidebar.selectbox("Processor", ["i3", "i5", "i7", "Ryzen 5", "Ryzen 7"])
gpu = st.sidebar.selectbox("GPU", ["Intel UHD", "NVIDIA", "AMD"])
ram = st.sidebar.slider("RAM (GB)", 4, 32, 8)
storage = st.sidebar.slider("Storage (GB)", 128, 1024, 512)

input_data = pd.DataFrame([{
    "Brand": brand,
    "Processor": processor,
    "GPU": gpu,
    "RAM": ram,
    "Storage": storage
}])

if st.button("🔮 Prediksi Harga"):
    predicted_price = reg_model.predict(input_data)[0]

    inflation_rate = 0.08
    years = 2
    price_2026 = predicted_price * ((1 + inflation_rate) ** years)

    st.subheader("📊 Hasil Prediksi")
    st.write(f"💰 Prediksi Harga Saat Ini: **Rp {int(predicted_price):,}**")
    st.write(f"📈 Prediksi Harga 2026: **Rp {int(price_2026):,}**")

    if price_2026 / predicted_price > 1.15:
        st.success("💚 Laptop ini WORTH IT untuk jangka panjang!")
    else:
        st.warning("⚠️ Pertimbangkan opsi lain.")
