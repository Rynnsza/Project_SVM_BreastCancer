import nbformat as nbf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import pickle
import numpy as np

# 1. Create the notebook
nb = nbf.v4.new_notebook()
text = '## SVM Breast Cancer Classification Notebook\nSesuai instruksi untuk latihan SVM.'
code1 = 'import pandas as pd\nimport numpy as np\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.svm import SVC\nfrom sklearn.metrics import accuracy_score\nimport pickle'
code2 = 'df = pd.read_csv("breast_cancer.csv")\ndf.head()'
code3 = '# Memeriksa data yang kosong\ndf.isna().sum()'
code4 = '# Menghapus kolom id dan Unnamed: 32\ndf.drop(df.columns[[-1, 0]], axis=1, inplace=True)\ndf.info()'
code5 = '# Membagi data X dan y\n# X adalah variabel input, y adalah variabel target\nsemua = list(df.columns[1:31])\nX = df.loc[:, semua]\ny = df[["diagnosis"]]\nprint(X.shape)\nprint(y.shape)'
code6 = '# Map target labels M=1, B=0\ny = y["diagnosis"].map({"M": 1, "B": 0})\n\n# Split data using 70% training, 30% testing\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)\nprint("Size of training set:", X_train.shape)\nprint("Size of testing set:", X_test.shape)'
code7 = '# Membangun Model SVM\nmodel = SVC(kernel="linear", random_state=42)\nmodel.fit(X_train, y_train)\n\n# Prediksi dan Evaluasi\npred = model.predict(X_test)\nprint("Akurasi: ", accuracy_score(y_test, pred))'
code8 = '# Simpan model untuk digunakan di Streamlit\nwith open("svm_model.pkl", "wb") as f:\n    pickle.dump(model, f)'

nb['cells'] = [
    nbf.v4.new_markdown_cell(text),
    nbf.v4.new_code_cell(code1),
    nbf.v4.new_code_cell(code2),
    nbf.v4.new_code_cell(code3),
    nbf.v4.new_code_cell(code4),
    nbf.v4.new_code_cell(code5),
    nbf.v4.new_code_cell(code6),
    nbf.v4.new_code_cell(code7),
    nbf.v4.new_code_cell(code8),
]
with open('svm.ipynb', 'w') as f:
    nbf.write(nb, f)

# 2. Run the actual training code so we have svm_model.pkl ready
df = pd.read_csv('breast_cancer.csv')
df.drop(df.columns[[-1, 0]], axis=1, inplace=True)
semua = list(df.columns[1:31])
X = df.loc[:, semua]
y = df['diagnosis'].map({'M': 1, 'B': 0})
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = SVC(kernel='linear', random_state=42)
model.fit(X_train, y_train)
with open('svm_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print('Notebook svm.ipynb and model svm_model.pkl generated successfully.')
