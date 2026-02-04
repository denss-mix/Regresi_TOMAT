import pandas as pd
import joblib
import streamlit as st

st.set_page_config(
    page_title="Regresi Penjualan Tomat",
    page_icon="🍅",
    layout="centered"
)


st.markdown(
    """
    <style>
    .main {
        background-color: #fff5f5;
    }
    h1 {
        color: #c0392b;
    }
    h2, h3 {
        color: #27ae60;
    }
    .stButton>button {
        background-color: #e74c3c;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 16px;
    }
    .stButton>button:hover {
        background-color: #c0392b;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.sidebar.title("ℹ️ Informasi")
st.sidebar.success("Dibuat oleh **Aden Bagus Susilo**")


col1, col2 = st.columns([1, 4])

with col1:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/8/88/Bright_red_tomato_and_cross_section02.jpg",
        width=100
    )

with col2:
    st.markdown("## 🍅 Regresi Penjualan Tomat")

st.markdown(
    "Aplikasi *machine learning regression* untuk memprediksi **total penjualan tomat** "
    "berdasarkan fitur **`Harga`, `Hari`, `Cuaca`, dan `Promo`**."
)

st.divider()


model_forest = joblib.load("model_forest.joblib")


harga = st.slider("💰 Harga Tomat", 0, 20000, 7000)

hari = st.selectbox(
    "📅 Hari",
    ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
)

cuaca = st.selectbox(
    "🌤️ Cuaca",
    ["Cerah", "Berawan", "Mendung", "Hujan"]
)

promo = st.pills(
    "🏷️ Promo",
    ["Ya", "Tidak"],
    default="Tidak"
)

if st.button("🔮 Prediksi Penjualan"):
    data_baru = pd.DataFrame(
        [[harga, hari, cuaca, promo]],
        columns=["Harga", "Hari", "Cuaca", "Promo"]
    )

    prediksi = model_forest.predict(data_baru)[0]

    st.success(f"🍅 **Prediksi total penjualan: {prediksi:.0f} unit**")
    st.balloons()
