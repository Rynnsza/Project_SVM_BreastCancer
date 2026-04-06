import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Prediksi Kanker Payudara",
    page_icon="⚕️",
    layout="wide"
)

# Load the trained SVM model
@st.cache_resource
def load_model():
    with open('svm_model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
except Exception as e:
    st.error("Model svm_model.pkl tidak ditemukan. Silakan jalankan sel di svm.ipynb terlebih dahulu untuk membuat model.")
    st.stop()

# Fitur yang digunakan dalam model Breast Cancer
feature_names_mean = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'smoothness_mean', 'compactness_mean', 'concavity_mean',
    'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean'
]

feature_names_se = [
    'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se',
    'concave points_se', 'symmetry_se', 'fractal_dimension_se'
]

feature_names_worst = [
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
    'smoothness_worst', 'compactness_worst', 'concavity_worst',
    'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# Labels to display according to image (using scikit-learn standard names as shown in the picture)
labels_mean = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness', 'mean compactness', 'mean concavity', 'mean concave points', 'mean symmetry', 'mean fractal dimension']
labels_se = ['radius error', 'texture error', 'perimeter error', 'area error', 'smoothness error', 'compactness error', 'concavity error', 'concave points error', 'symmetry error', 'fractal dimension error']
labels_worst = ['worst radius', 'worst texture', 'worst perimeter', 'worst area', 'worst smoothness', 'worst compactness', 'worst concavity', 'worst concave points', 'worst symmetry', 'worst fractal dimension']

# Sidebar Navigation
st.sidebar.markdown("**Navigasi**")
menu = st.sidebar.selectbox("", ["Halaman Utama", "Tentang Kami", "Kontak"])

if menu == "Halaman Utama":
    # Header Aplikasi
    st.markdown("## Aplikasi Web Machine Learning")
    st.markdown("## Prediksi Kanker Payudara")
    st.markdown("### Menggunakan Algoritma SVM")
    st.markdown("---")

    # 3 Columns Layout
    col1, col2, col3 = st.columns(3)
    
    input_data = []

    with col1:
        for label, feature in zip(labels_mean, feature_names_mean):
            val = st.text_input(label, value="0.0")
            input_data.append(float(val) if val.replace('.','',1).isdigit() else 0.0)
            
    with col2:
        for label, feature in zip(labels_se, feature_names_se):
            val = st.text_input(label, value="0.0")
            input_data.append(float(val) if val.replace('.','',1).isdigit() else 0.0)

    with col3:
        for label, feature in zip(labels_worst, feature_names_worst):
            val = st.text_input(label, value="0.0")
            input_data.append(float(val) if val.replace('.','',1).isdigit() else 0.0)

    # Convert list to array numpy 2D
    input_array = np.array([input_data])
    
    st.markdown("---")
    if st.button("Lakukan Prediksi"):
        prediction = model.predict(input_array)
        
        if prediction[0] == 1:
            st.error("### Hasil Prediksi: Terdiagnosis Kanker Payudara **Malignant (Ganas)**")
            st.markdown("Pasien disarankan untuk segera melakukan konsultasi lebih lanjut dengan dokter spesialis onkologi.")
        else:
            st.success("### Hasil Prediksi: Terdiagnosis Tumor **Benign (Jinak)**")
            st.markdown("Tumor diindikasikan jinak. Namun, tetap disarankan untuk melakukan pemeriksaan rutin.")

elif menu == "Tentang Kami":
    st.title("Tentang Kami")
    st.write("Aplikasi ini dikembangkan untuk memprediksi kanker payudara menggunakan Support Vector Machine.")

elif menu == "Kontak":
    st.title("Kontak")
    st.write("Hubungi kami untuk informasi lebih lanjut.")
