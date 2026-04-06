# Breast Cancer Classification using SVM

**Project_SVM_BreastCancer** adalah sebuah proyek *Machine Learning* yang bertujuan untuk mendeteksi dan mengklasifikasikan kanker payudara (jinak/ganas) berdasarkan fitur-fitur klinis menggunakan algoritma **Support Vector Machine (SVM)**. Proyek ini mencakup seluruh *pipeline* dari prapemrosesan data, analisis data eksploratif (EDA), pelatihan model, hingga evaluasi kinerja model.

## 🌟 Fitur Utama

* **Prapemrosesan Data (Data Preprocessing)**: Penanganan *missing values*, normalisasi/standarisasi data (StandardScaler), dan *feature selection*.
* **Analisis Data Eksploratif (EDA)**: Visualisasi distribusi data dan korelasi antar fitur untuk memahami pola dataset.
* **Pemodelan SVM**: Implementasi algoritma Support Vector Machine dengan penyetelan *hyperparameter* (seperti kernel linear/RBF, parameter C, dan gamma) menggunakan GridSearchCV.
* **Evaluasi Model**: Pengukuran kinerja model menggunakan metrik *Accuracy, Precision, Recall, F1-Score*, dan visualisasi *Confusion Matrix*.
* **Prediksi Klasifikasi**: Skrip inferensi untuk memprediksi data baru berdasarkan model yang telah dilatih.

## 🛠 Teknologi yang Digunakan

* **Bahasa Pemrograman**: Python 3.8+
* **Library Machine Learning**: `scikit-learn`
* **Manipulasi & Analisis Data**: `pandas`, `numpy`
* **Visualisasi Data**: `matplotlib`, `seaborn`
* **Environment**: Jupyter Notebook / IDE Python

## 📋 Prasyarat Instalasi

Pastikan Anda telah menginstal **Python 3.8** atau versi yang lebih baru di sistem Anda. Disarankan menggunakan *virtual environment* (seperti `venv` atau `conda`).

1. **Clone Repository**
   ```bash
   git clone [https://github.com/Rynnsza/Project_SVM_BreastCancer.git](https://github.com/Rynnsza/Project_SVM_BreastCancer.git)
   cd Project_SVM_BreastCancer

2. **Buat Virtual Environment (Opsional namun disarankan)**
   ```bash
   python -m venv venv
   # Untuk Windows:
   venv\Scripts\activate
   # Untuk macOS/Linux:
   source venv/bin/activate

3. **Instal Dependensi**
   ```bash
   pip install -r requirements.txt
(Catatan: Jika file requirements.txt belum ada, Anda bisa menginstal pustaka utama dengan perintah: pip install pandas numpy scikit-learn matplotlib seaborn jupyter)

## 📂 Susunan Project
  ```bash
  Project_SVM_BreastCancer/
  │
  ├── dataset/                # Folder berisi dataset (misal: breast_cancer.csv)
  ├── notebooks/              # Jupyter Notebooks untuk EDA dan eksperimen model
  │   └── SVM_BreastCancer_Analysis.ipynb
  ├── src/                    # Source code utama Python
  │   ├── preprocess.py       # Skrip untuk membersihkan dan menyiapkan data
  │   ├── train.py            # Skrip untuk melatih dan menyimpan model SVM
  │   └── predict.py          # Skrip untuk melakukan prediksi pada data baru
  ├── models/                 # Model yang sudah dilatih disimpan di sini (.pkl / .joblib)
  ├── requirements.txt        # Daftar dependensi library Python
  └── README.md               # Dokumentasi proyek
