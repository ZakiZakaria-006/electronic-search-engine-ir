import re
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Inisialisasi Sastrawi sekali di tingkat modul
_stemmer = StemmerFactory().create_stemmer()
_sastrawi_stopwords = set(StopWordRemoverFactory().get_stop_words())

CUSTOM_STOPWORDS = {
    "dan", "yang", "di", "ke", "dari", "untuk", "dengan", "pada", "adalah",
    "ini", "itu", "atau", "juga", "tidak", "ada", "bisa", "dapat", "akan",
    "sudah", "telah", "lebih", "sangat", "sekali", "aja", "saja", "nya",
    "lah", "kah", "pun", "per", "oleh", "sebagai", "dalam", "antara",
    "hingga", "sampai", "serta", "maupun", "namun", "tetapi", "tapi",
    "jika", "bila", "kalau", "karena", "sebab", "agar", "supaya",
    "cod", "gratis", "ongkir", "promo", "diskon", "murah", "terlaris",
    "termurah", "terbaru", "best", "seller", "bestseller", "original",
    "ori", "asli", "garansi", "resmi", "ready", "stock", "stok",
    "siap", "kirim", "cepat", "free", "gift", "bonus", "paket", "isi",
    "pcs", "unit", "buah", "set", "type", "tipe", "seri", "series",
    "model", "versi", "version", "edition", "edisi", "new", "baru",
    "by", "with", "for", "and", "the", "of", "in", "on", "to", "a", "an",
    "rp", "rb", "ribu", "jt", "juta"
}
STOPWORDS = _sastrawi_stopwords.union(CUSTOM_STOPWORDS)

# Kamus normalisasi e-commerce elektronik
NORMALIZATION_MAP = {
    "vacum": "vacuum",
    "vakum": "vacuum",
    "blutooth": "bluetooth",
    "blutut": "bluetooth",
    "wireles": "wireless",
    "portabel": "portable",
    "portebel": "portable",
    "cas": "charger",
    "ngecas": "charger",
    "charge": "charger",
    "batre": "baterai",
    "batrei": "baterai",
    "batere": "baterai",
    "remote": "remot",
    "kontak": "kontak",
    "stopkontak": "stop kontak",
    "magicom": "magic com",
    "ricecooker": "rice cooker",
    "seterika": "setrika",
    "gosokan": "setrika",
    "kipasangin": "kipas angin",
    "mesincuci": "mesin cuci",
}

_stem_cache: dict[str, str] = {}


def cached_stem(token: str) -> str:
    if token not in _stem_cache:
        _stem_cache[token] = _stemmer.stem(token)
    return _stem_cache[token]


def normalize_units_and_typos(text: str) -> str:
    # Gabungkan angka dengan satuan umum (mis. "8 kg" -> "8kg", "500 watt" -> "500watt")
    text = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*(kg|g|gr|gram|ml|l|liter|watt|w|volt|v|mah|inch|in|cm|mm|m|gb|tb|hz)\b",
        r"\1\2",
        text,
    )
    words = text.split()
    normalized_words = [NORMALIZATION_MAP.get(w, w) for w in words]
    return " ".join(normalized_words)


def preprocess_with_steps(text: str) -> dict:
    """Mengembalikan hasil tiap tahapan preprocessing untuk transparansi & demo."""
    raw = str(text) if pd.notna(text) else ""

    # 1. Cleaning karakter non-alfanumerik & URL
    cleaned = re.sub(r"http\S+|www\.\S+", " ", raw)
    cleaned = re.sub(r"[^a-zA-Z0-9\s.,]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # 2. Case folding
    casefolded = cleaned.lower()

    # 3. Normalisasi typo & satuan
    normalized = normalize_units_and_typos(casefolded)

    # 4. Tokenisasi
    tokens = re.findall(r"[a-z0-9]+", normalized)

    # 5. Stopword removal (pertahankan token panjang >= 2 atau angka+satuan)
    filtered_tokens = [
        t for t in tokens if t not in STOPWORDS and (len(t) >= 2 or t.isdigit())
    ]

    # 6. Stemming Sastrawi
    stemmed_tokens = [cached_stem(t) for t in filtered_tokens]

    return {
        "raw": raw,
        "cleaned": cleaned,
        "casefolded": casefolded,
        "normalized": normalized,
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "stemmed_tokens": stemmed_tokens,
        "clean_text": " ".join(stemmed_tokens),
    }


def preprocess_text(text: str) -> list[str]:
    return preprocess_with_steps(text)["stemmed_tokens"]


def parse_terjual(val) -> int:
    if pd.isna(val):
        return 0
    s = str(val).lower().replace("terjual", "").replace("+", "").strip()
    s = s.replace(",", ".")
    try:
        if "rb" in s:
            return int(float(s.replace("rb", "").strip()) * 1000)
        if "jt" in s:
            return int(float(s.replace("jt", "").strip()) * 1_000_000)
        return int(float(re.sub(r"[^0-9.]", "", s) or 0))
    except ValueError:
        return 0


def parse_harga(val) -> int:
    if pd.isna(val):
        return 0
    digits = re.sub(r"[^0-9]", "", str(val))
    return int(digits) if digits else 0


def load_and_prepare_dataset(csv_path: str) -> pd.DataFrame:
    # Auto-deteksi separator (koma atau titik koma)
    df = pd.read_csv(csv_path, sep=None, engine="python")
    df = df.dropna(how="all").reset_index(drop=True)
    df["doc_id"] = [f"D{i+1:03d}" for i in range(len(df))]

    # Cari kolom teks yang bukan URL dan bukan ID
    candidate_cols = []
    for c in df.columns:
        if c == "doc_id":
            continue
        col_low = str(c).lower()
        if any(bad in col_low for bad in ["url", "link", "http", "img", "image", "gambar", "id", "sku", "shop", "toko"]):
            continue
        sample_vals = df[c].dropna().astype(str)
        if not sample_vals.empty and not sample_vals.str.startswith("http").any():
            # Pastikan bukan kolom angka murni
            if not sample_vals.str.replace(r"[0-9.,Rp+\s-]", "", regex=True).eq("").all():
                avg_len = sample_vals.str.len().mean()
                candidate_cols.append((c, avg_len))

    if candidate_cols:
        title_col = max(candidate_cols, key=lambda x: x[1])[0]
    else:
        # Fallback absolut: kolom ke-2 atau ke-1 jika hanya 1 kolom
        title_col = df.columns[1] if len(df.columns) > 2 else df.columns[0]

    sold_col = next((c for c in df.columns if "terjual" in str(c).lower() or "sold" in str(c).lower()), None)
    price_col = next((c for c in df.columns if "harga" in str(c).lower() or "price" in str(c).lower()), None)
    rating_col = next((c for c in df.columns if "rating" in str(c).lower() or "bintang" in str(c).lower()), None)
    loc_col = next((c for c in df.columns if "loc" in str(c).lower() or "kota" in str(c).lower() or "asal" in str(c).lower()), None)
    url_col = next((c for c in df.columns if "url" in str(c).lower() or "link" in str(c).lower()), None)

    df["detected_title_col"] = str(title_col)
    df["raw_columns"] = ", ".join([str(c) for c in df.columns if c not in ["doc_id", "detected_title_col", "raw_columns"]])

    df["title"] = df[title_col].fillna("").astype(str)
    df["terjual_raw"] = df[sold_col].fillna("0").astype(str) if sold_col else "0"
    df["terjual_num"] = df["terjual_raw"].apply(parse_terjual)
    df["harga_raw"] = df[price_col].fillna("-").astype(str) if price_col else "-"
    df["harga_rp"] = df["harga_raw"].apply(parse_harga)
    df["rating_num"] = pd.to_numeric(df[rating_col], errors="coerce").fillna(0.0) if rating_col else 0.0
    df["location"] = df[loc_col].fillna("Indonesia").astype(str) if loc_col else "Indonesia"
    df["url"] = df[url_col].fillna("").astype(str) if url_col else ""

    df["tokens"] = df["title"].apply(preprocess_text)
    df["clean_text"] = df["tokens"].apply(lambda toks: " ".join(toks))
    return df