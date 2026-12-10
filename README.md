# ShopeeIR – Search Engine Produk Elektronik Shopee

Aplikasi *search engine* berbasis **Vector Space Model (TF-IDF + Cosine Similarity)** dan **Boolean Retrieval** untuk mencari produk elektronik dari katalog Shopee Mall Indonesia. Dibangun dengan Python dan Streamlit sebagai project mata kuliah Information Retrieval.

🔗 **Demo:** (Ganti ke mode gelap (dark mode) untuk hasil yang lebih memuaskan) [electronic-search-engine-ir.streamlit.app](https://electronic-search-engine-ir-gxkwfpwy26lrrfwnjxxrbb.streamlit.app/)

---

## Latar Belakang

Judul produk di marketplace umumnya panjang dan tidak beraturan: berisi kata promosi (*COD, gratis ongkir, original*), nama produk yang diulang, serta variasi penulisan. Di sisi lain, pengguna sering melakukan salah ketik saat mencari (misalnya *"vacum"* atau *"blutut"*). Pencarian berbasis pencocokan kata secara langsung tidak mampu menangani hal tersebut dan tidak dapat mengurutkan hasil berdasarkan relevansi.

ShopeeIR dibangun untuk membersihkan teks judul produk, menangani typo, dan menampilkan produk yang paling relevan terhadap query pengguna dalam urutan peringkat.

## Fitur

| Halaman | Deskripsi |
|---|---|
| **Pencarian Produk** | Pencarian dengan metode VSM atau Boolean, pilihan Top-k (5/10), tampilan Grid/List, detail bobot TF-IDF tiap hasil, serta penandaan relevansi dengan perhitungan *Live Precision@k* |
| **Demo Preprocessing** | Visualisasi setiap tahap preprocessing untuk teks bebas maupun dokumen dari dataset |
| **Validasi Model** | Rincian perhitungan TF, IDF, bobot, dot product, dan cosine similarity untuk memverifikasi skor ranking |
| **Evaluasi Sistem** | Evaluasi 13 query benchmark dan perbandingan performa VSM vs Boolean |

## Dataset

- **Sumber:** Hasil scraping Shopee Mall kategori Elektronik (8 September 2026) menggunakan Web Scraper
- **Jumlah dokumen:** 490 produk
- **Kosakata unik:** 1.817 term (setelah preprocessing)
- **Atribut:** `ProductName`, `Price`, `Rating`, `Discount`, `Location`, `ItemSold`

Teks yang diindeks adalah nama produk (`ProductName`). Atribut `Rating` dan `ItemSold` digunakan sebagai *tie-breaker* saat pengurutan hasil.

## Metode

### Preprocessing

1. **Cleaning** – menghapus URL dan karakter non-alfanumerik
2. **Case folding** – mengubah seluruh huruf menjadi huruf kecil
3. **Normalisasi** – memperbaiki typo umum e-commerce (`vacum` → `vacuum`, `blutut` → `bluetooth`) dan menggabungkan angka dengan satuan (`8 kg` → `8kg`)
4. **Tokenisasi**
5. **Stopword removal** – stopword Sastrawi ditambah stopword khusus e-commerce (*promo, cod, gratis, ongkir, original*, dll.)
6. **Stemming** – menggunakan Sastrawi (`penyedot` → `sedot`)

Contoh:

```
Input  : "Promo!! Vacum Cleaner Portable 8 kg Wireless Murah COD"
Output : ['vacuum', 'cleaner', 'portable', '8kg', 'wireless']
```

### Vector Space Model

Pembobotan menggunakan *log-frequency* TF-IDF:

```
W(t,d) = (1 + log10 tf(t,d)) × log10(N / df(t))
```

Kemiripan query dan dokumen dihitung dengan cosine similarity:

```
cos(q,d) = Σ W(t,q)·W(t,d) / (||q|| × ||d||)
```

Hasil diurutkan berdasarkan skor cosine, lalu jumlah term yang cocok, jumlah terjual, dan rating.

### Boolean Retrieval

- Menggunakan *inverted index*
- Mendukung operator `AND`, `OR`, `NOT`, dan tanda kurung
- Kata tanpa operator otomatis dihubungkan dengan `AND`
- Query dikonversi ke notasi *postfix* (algoritma Shunting-yard) sebelum dievaluasi
- Hasil diurutkan berdasarkan jumlah term cocok, jumlah terjual, dan rating

## Hasil Evaluasi

Evaluasi dilakukan pada 13 query benchmark. Dokumen dianggap relevan jika mengandung seluruh kata kunci utama query.

| Metrik | VSM | Boolean |
|---|---|---|
| Precision@5 | **0.8154** | 0.6923 |
| Precision@10 | **0.7846** | 0.5538 |
| Recall@10 | **0.5519** | 0.4153 |
| MAP@10 | **0.9089** | 0.6846 |
| MRR | **0.9231** | 0.8462 |

VSM unggul di seluruh metrik karena mampu memberikan skor relevansi bertingkat, sedangkan Boolean hanya membedakan dokumen cocok dan tidak cocok.

## Struktur Project

```
.
├── app.py                  # Aplikasi Streamlit
├── requirements.txt
├── data/
│   └── Elektronik shopee-co-id-2026-09-08.csv
└── src/
    ├── preprocessing.py    # Preprocessing & pemuatan dataset
    ├── vsm_model.py        # Vector Space Model (TF-IDF + Cosine)
    ├── boolean_model.py    # Boolean Retrieval
    └── evaluation.py       # Query benchmark & metrik evaluasi
```

## Cara Menjalankan di Lokal

1. Clone repository

   ```bash
   git clone https://github.com/<username>/<nama-repo>.git
   cd <nama-repo>
   ```

2. (Opsional) Buat virtual environment

   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. Instal dependensi

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi

   ```bash
   streamlit run app.py
   ```

5. Buka `http://localhost:8501` di browser

## Teknologi

- [Python](https://www.python.org/) 3.10+
- [Streamlit](https://streamlit.io/) – antarmuka web
- [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) – pengolahan data
- [Sastrawi](https://github.com/har07/PySastrawi) – stemming & stopword Bahasa Indonesia

## Tim Pengembang

| Nama | NIM |
|---|---|
| Mohammad Yomandiguna Zakaria | `<2410511130>` |
| Aldin Aimar Massad | `<2410511110>` |
| Muhammad Khalif | `<2410511122>` |

Program Studi Informatika – UPN "Veteran" Jakarta