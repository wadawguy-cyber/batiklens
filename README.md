# Klasifikasi Batik Papua

Aplikasi Streamlit ini membandingkan prediksi KNN dan SVM dari satu gambar batik.
Praproses mengikuti notebook pelatihan dan memakai empat fitur GLCM.

## Menjalankan di Windows

Dari PowerShell di folder proyek, gunakan Python 3.10.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat localhost yang dicetak di terminal. Pilih Upload gambar untuk
drag-and-drop atau memilih file. Pilih Kamera untuk mengambil foto dan izinkan
akses kamera di browser. Prediksi muncul otomatis setelah gambar dipilih atau foto diambil.

Model bawaan ada di `models/model_KNN.joblib` dan `models/model_SVM.joblib`.
Gunakan hanya artefak model dari sumber tepercaya. Versi scikit-learn dikunci
ke 1.6.1 agar sesuai dengan model dari notebook.

KNN menampilkan proporsi suara tetangga. SVM mengubah margin keputusan menjadi
skor relatif per kelas dengan softmax. Kedua angka ditampilkan dalam persen.

## Deployment

Unggah proyek (termasuk kedua model, requirements, dan konfigurasi Streamlit)
ke repositori GitHub yang diizinkan untuk menyimpan model. Di Streamlit
Community Cloud, pilih repositori dan `app.py` sebagai entry point. Pilih Python
3.10 pada pengaturan lanjutan sebelum deploy. Buka URL HTTPS aplikasi dan
izinkan kamera untuk menguji pengambilan foto.
