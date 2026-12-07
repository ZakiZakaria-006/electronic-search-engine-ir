import time
import streamlit as st
import pandas as pd
from src.preprocessing import load_and_prepare_dataset, preprocess_with_steps
from src.boolean_model import BooleanRetrievalEngine
from src.vsm_model import VSMSearchEngine
from src.evaluation import run_full_evaluation

st.set_page_config(
    page_title="Electronic Search Engine - IR",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# INISIALISASI STATE TEMA & NAVIGASI
# ---------------------------------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Pencarian Produk"
if "active_query" not in st.session_state:
    st.session_state["active_query"] = "pompa galon elektrik"

DATA_PATH = "data/Elektronik shopee-co-id-2026-09-08.csv"


@st.cache_resource
def init_engines():
    frame = load_and_prepare_dataset(DATA_PATH)
    return frame, VSMSearchEngine(frame), BooleanRetrievalEngine(frame)


try:
    df, vsm_engine, bool_engine = init_engines()
except FileNotFoundError:
    st.error(
        f"Dataset tidak ditemukan di `{DATA_PATH}`. Pastikan file CSV berada di folder `data/`."
    )
    st.stop()

# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION & THEME SWITCHER (GAYA ADMINEX)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">❖</div>
            <div>
                <div class="sidebar-brand-title">ShopeeIR</div>
                <div class="sidebar-brand-sub">Catalog & Search Engine</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section">TAMPILAN</div>', unsafe_allow_html=True)
    dark_toggle = st.toggle(
        "🌙 Dark Mode" if st.session_state["dark_mode"] else "☀️ Light Mode",
        value=st.session_state["dark_mode"],
        key="theme_switch",
    )
    if dark_toggle != st.session_state["dark_mode"]:
        st.session_state["dark_mode"] = dark_toggle
        st.rerun()

    st.markdown('<div class="sidebar-section">E-COMMERCE IR</div>', unsafe_allow_html=True)
    nav_items = [
        ("🛍️", "Pencarian Produk"),
        ("⚙️", "Demo Preprocessing"),
        ("🧮", "Validasi Model"),
        ("📊", "Evaluasi Sistem"),
    ]
    for icon, label in nav_items:
        is_active = st.session_state["active_page"] == label
        if st.button(
            f"{icon}  {label}",
            key=f"nav_{label}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["active_page"] = label
            st.rerun()

    st.markdown('<div class="sidebar-section">RINGKASAN KORPUS</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sidebar-stats">
            <div class="s-stat-row"><span>Total Dokumen</span><b>{len(df):,}</b></div>
            <div class="s-stat-row"><span>Kosakata Unik</span><b>{len(vsm_engine.idf):,}</b></div>
            <div class="s-stat-row"><span>Model Aktif</span><b>VSM & Boolean</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# PALET WARNA DINAMIS (LIGHT MODE / DARK MODE)
# ---------------------------------------------------------------------------
is_dark = st.session_state["dark_mode"]

if is_dark:
    palette = {
        "bg": "#0f172a",
        "sidebar_bg": "#111827",
        "card_bg": "#1e293b",
        "card_hover": "#263349",
        "ink": "#f1f5f9",
        "muted": "#94a3b8",
        "border": "#334155",
        "input_bg": "#1e293b",
        "primary": "#3b82f6",
        "primary_hover": "#2563eb",
        "primary_soft": "rgba(59, 130, 246, 0.18)",
        "badge_green_bg": "rgba(16, 185, 129, 0.18)",
        "badge_green_ink": "#34d399",
        "thumb_bg": "linear-gradient(135deg, #1e293b 0%, #0f172a 100%)",
        "shadow": "0 4px 14px rgba(0, 0, 0, 0.35)",
    }
else:
    palette = {
        "bg": "#f5f7fb",
        "sidebar_bg": "#ffffff",
        "card_bg": "#ffffff",
        "card_hover": "#f8fafc",
        "ink": "#1e293b",
        "muted": "#64748b",
        "border": "#e2e8f0",
        "input_bg": "#ffffff",
        "primary": "#2563eb",
        "primary_hover": "#1d4ed8",
        "primary_soft": "#eff6ff",
        "badge_green_bg": "#ecfdf5",
        "badge_green_ink": "#059669",
        "thumb_bg": "linear-gradient(135deg, #f8fafc 0%, #eef2f6 100%)",
        "shadow": "0 2px 10px rgba(15, 23, 42, 0.04)",
    }

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {{
    --bg: {palette['bg']};
    --sidebar-bg: {palette['sidebar_bg']};
    --card-bg: {palette['card_bg']};
    --card-hover: {palette['card_hover']};
    --ink: {palette['ink']};
    --muted: {palette['muted']};
    --border: {palette['border']};
    --input-bg: {palette['input_bg']};
    --primary: {palette['primary']};
    --primary-hover: {palette['primary_hover']};
    --primary-soft: {palette['primary_soft']};
    --badge-green-bg: {palette['badge_green_bg']};
    --badge-green-ink: {palette['badge_green_ink']};
    --thumb-bg: {palette['thumb_bg']};
    --shadow: {palette['shadow']};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink);
}}

.stApp {{
    background-color: var(--bg);
    color: var(--ink);
}}

/* Header & Footer Streamlit */
header[data-testid="stHeader"] {{
    background: transparent;
}}
#MainMenu, footer {{
    visibility: hidden;
}}

.block-container {{
    max-width: 1360px;
    padding-top: 1.4rem;
    padding-bottom: 3rem;
}}

/* Container Card Terpadu */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--card-bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    box-shadow: var(--shadow);
    padding: 4px 6px;
}}

/* Sidebar Styling */
section[data-testid="stSidebar"] {{
    background-color: var(--sidebar-bg);
    border-right: 1px solid var(--border);
}}
section[data-testid="stSidebar"] * {{
    color: var(--ink);
}}
.sidebar-brand {{
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 4px 18px 4px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
}}
.sidebar-logo {{
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: var(--primary);
    color: #ffffff !important;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    font-weight: 800;
}}
.sidebar-brand-title {{
    font-size: 18px;
    font-weight: 800;
    letter-spacing: -0.4px;
    line-height: 1.1;
}}
.sidebar-brand-sub {{
    font-size: 11px;
    color: var(--muted) !important;
    margin-top: 2px;
}}
.sidebar-section {{
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 1.1px;
    color: var(--muted) !important;
    margin: 18px 0 8px 4px;
}}
.sidebar-stats {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
}}
.s-stat-row {{
    display: flex;
    justify-content: space-between;
    font-size: 12.5px;
    padding: 5px 0;
    border-bottom: 1px dashed var(--border);
}}
.s-stat-row:last-child {{
    border-bottom: none;
}}
.s-stat-row span {{
    color: var(--muted) !important;
}}

/* Top Bar & Header */
.topbar-wrap {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 18px;
}}
.page-title {{
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -0.6px;
    color: var(--ink);
    margin: 0;
}}
.page-subtitle {{
    font-size: 13.5px;
    color: var(--muted);
    margin-top: 3px;
}}
.user-pill {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 6px 14px 6px 8px;
    box-shadow: var(--shadow);
}}
.user-avatar {{
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: var(--primary);
    color: #ffffff;
    font-size: 12px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
}}
.user-meta {{
    font-size: 12px;
    line-height: 1.2;
}}
.user-meta b {{
    display: block;
    color: var(--ink);
}}
.user-meta span {{
    color: var(--muted);
    font-size: 11px;
}}

/* Inputs & Buttons */
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea,
div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
div[data-testid="stMultiSelect"] [data-baseweb="select"] > div {{
    background-color: var(--input-bg) !important;
    color: var(--ink) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}}
div[data-testid="stTextInput"] input::placeholder {{
    color: var(--muted) !important;
}}

.stButton > button {{
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    border: 1px solid var(--border) !important;
    background-color: var(--card-bg) !important;
    color: var(--ink) !important;
    transition: all 0.16s ease;
}}
.stButton > button:hover {{
    border-color: var(--primary) !important;
    color: var(--primary) !important;
    background-color: var(--primary-soft) !important;
}}
.stButton > button[kind="primary"] {{
    background-color: var(--primary) !important;
    border-color: var(--primary) !important;
    color: #ffffff !important;
}}
.stButton > button[kind="primary"]:hover {{
    background-color: var(--primary-hover) !important;
    color: #ffffff !important;
}}

/* Sidebar active button left-align */
section[data-testid="stSidebar"] .stButton > button {{
    justify-content: flex-start !important;
    padding-left: 14px !important;
    min-height: 40px;
}}

/* Radio & Checkbox text colors */
div[data-testid="stRadio"] label,
div[data-testid="stCheckbox"] label,
div[data-testid="stWidgetLabel"] label {{
    color: var(--ink) !important;
}}

/* Product Catalog Card (Adminex Style) */
.prod-card {{
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: var(--shadow);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    margin-bottom: 8px;
}}
.prod-card:hover {{
    transform: translateY(-2px);
    border-color: var(--primary);
}}
.prod-banner {{
    background: var(--thumb-bg);
    padding: 14px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
}}
.badge-rank {{
    background: var(--primary);
    color: #ffffff;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
}}
.badge-score {{
    background: var(--badge-green-bg);
    color: var(--badge-green-ink);
    font-size: 11.5px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
}}
.prod-body {{
    padding: 16px;
}}
.prod-meta-top {{
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 6px;
}}
.prod-title {{
    font-size: 14.5px;
    font-weight: 700;
    line-height: 1.45;
    color: var(--ink);
    min-height: 62px;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
    margin-bottom: 10px;
}}
.prod-rating {{
    font-size: 12.5px;
    color: var(--muted);
    margin-bottom: 8px;
}}
.prod-rating b {{
    color: #f59e0b;
}}
.prod-price {{
    font-size: 19px;
    font-weight: 800;
    color: var(--ink);
    letter-spacing: -0.4px;
    margin-bottom: 12px;
}}
.prod-footer {{
    border-top: 1px solid var(--border);
    padding: 10px 16px;
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
    background: var(--card-hover);
}}
.prod-footer b {{
    color: var(--badge-green-ink);
}}

/* Metric Cards */
div[data-testid="stMetric"] {{
    background-color: var(--card-bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    box-shadow: var(--shadow);
}}
div[data-testid="stMetricLabel"] {{
    color: var(--muted) !important;
}}
div[data-testid="stMetricValue"] {{
    color: var(--ink) !important;
}}

/* Expander & Dataframe */
div[data-testid="stExpander"] {{
    background-color: var(--card-bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}}
div[data-testid="stExpander"] summary {{
    color: var(--ink) !important;
}}
hr {{
    border-color: var(--border) !important;
}}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# HEADER ATAS HALAMAN
# ---------------------------------------------------------------------------
page = st.session_state["active_page"]
page_descriptions = {
    "Pencarian Produk": "Jelajahi katalog produk elektronik menggunakan VSM (TF-IDF + Cosine) dan Boolean Retrieval",
    "Demo Preprocessing": "Visualisasi tahapan normalisasi teks, tokenisasi, stopword removal, dan stemming Sastrawi",
    "Validasi Model": "Verifikasi transparansi perhitungan manual bobot TF-IDF dan Cosine Similarity",
    "Evaluasi Sistem": "Pengukuran kinerja retrieval pada 13 benchmark query (P@5, P@10, R@10, MAP, MRR)",
}

st.markdown(
    f"""
    <div class="topbar-wrap">
        <div>
            <h1 class="page-title">{page}</h1>
            <div class="page-subtitle">{page_descriptions[page]}</div>
        </div>
        <div class="user-pill">
            <div class="user-avatar">IR</div>
            <div class="user-meta">
                <b>Shopee Elektronik</b>
                <span>{len(df)} Produk · {'Dark Mode' if is_dark else 'Light Mode'}</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ===========================================================================
# HALAMAN 1: PENCARIAN PRODUK (CATALOG GRID & LIST VIEW)
# ===========================================================================
if page == "Pencarian Produk":
    with st.container(border=True):
        top_info, top_reset = st.columns([5, 1])
        with top_info:
            st.markdown(
                "<div style='font-size:12.5px; color:var(--muted); padding-top:6px;'>"
                "💡 Masukkan kata kunci produk atau gunakan operator Boolean "
                "(<b>AND</b>, <b>OR</b>, <b>NOT</b>) untuk pencarian spesifik."
                "</div>",
                unsafe_allow_html=True,
            )
        with top_reset:
            if st.button("↺ Reset", use_container_width=True):
                st.session_state["active_query"] = "pompa galon elektrik"
                st.rerun()

        col_search, col_btn = st.columns([5, 1])
        with col_search:
            query_input = st.text_input(
                "Cari produk",
                value=st.session_state["active_query"],
                placeholder="Search products... (cth: pompa galon elektrik, setrika uap, stop kontak AND NOT kabel)",
                label_visibility="collapsed",
            )
            st.session_state["active_query"] = query_input
        with col_btn:
            st.button("🔍 Cari", type="primary", use_container_width=True)

        # Filter & Kontrol Bar
        c_method, c_topk, c_view = st.columns([3, 1.3, 1.3])
        with c_method:
            method = st.radio(
                "Metode Retrieval",
                ["VSM (TF-IDF + Cosine)", "Boolean Retrieval (AND / OR / NOT)"],
                horizontal=True,
            )
        with c_topk:
            top_k = st.radio("Jumlah Hasil", [5, 10], horizontal=True)
        with c_view:
            view_mode = st.radio("Tampilan", ["Grid", "List"], horizontal=True)

        # Pill Kategori / Query Cepat (Gaya Adminex Category Pills)
        sample_queries = [
            "pompa galon elektrik",
            "setrika uap",
            "kamera cctv wifi",
            "stop kontak AND NOT kabel",
            "timbangan OR blender",
            "kipas angin portable",
        ]
        pill_cols = st.columns(len(sample_queries))
        for i, sq in enumerate(sample_queries):
            is_current = query_input.strip().lower() == sq.lower()
            if pill_cols[i].button(
                sq,
                key=f"pill_{i}",
                use_container_width=True,
                type="primary" if is_current else "secondary",
            ):
                st.session_state["active_query"] = sq
                st.rerun()

    st.write("")

    # Eksekusi Pencarian
    if query_input.strip():
        start_time = time.perf_counter()
        if method.startswith("VSM"):
            results_df, q_tokens, total_matched = vsm_engine.search(query_input, top_k=top_k)
        else:
            results_df, q_tokens, total_matched = bool_engine.search(query_input, top_k=top_k)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # Bar Status & Live Precision@K
        status_col, token_col, metric_col = st.columns([3, 2, 1.3])
        with status_col:
            st.markdown(
                f"**Menampilkan {len(results_df)} dari {total_matched} produk cocok** "
                f"<span style='color:var(--muted);font-size:13px;'>({elapsed_ms:.2f} ms)</span>",
                unsafe_allow_html=True,
            )
        with token_col:
            with st.expander("Token Query Terproses"):
                st.code(str(q_tokens), language="text")

        if results_df.empty:
            st.info("Tidak ada produk yang cocok dengan kata kunci tersebut. Coba kata kunci lain.")
        else:
            relevance_values = []
            num_cols = 3 if view_mode == "Grid" else 1
            rows_list = list(results_df.iterrows())

            for start_idx in range(0, len(rows_list), num_cols):
                cols = st.columns(num_cols)
                for col_idx in range(num_cols):
                    item_idx = start_idx + col_idx
                    if item_idx >= len(rows_list):
                        break
                    rank = item_idx + 1
                    _, row = rows_list[item_idx]

                    score_badge = (
                        f"Cosine: {row['score']:.4f}"
                        if method.startswith("VSM")
                        else "Boolean Match"
                    )
                    harga_display = (
                        f"Rp {row['harga_raw']}"
                        if not str(row["harga_raw"]).lower().startswith("rp")
                        else row["harga_raw"]
                    )

                    with cols[col_idx]:
                        st.markdown(
                            f"""
                            <div class="prod-card">
                                <div class="prod-banner">
                                    <span class="badge-rank">#{rank:02d} · {row['doc_id']}</span>
                                    <span class="badge-score">{score_badge}</span>
                                </div>
                                <div class="prod-body">
                                    <div class="prod-meta-top">
                                        <span>Elektronik</span>
                                        <span>{row['location']}</span>
                                    </div>
                                    <div class="prod-title" title="{row['title']}">{row['title']}</div>
                                    <div class="prod-rating">
                                        <b>★ {row['rating_num']:.1f}</b> &nbsp;·&nbsp; Term cocok: {row['term_cocok']}
                                    </div>
                                    <div class="prod-price">{harga_display}</div>
                                </div>
                                <div class="prod-footer">
                                    <span>Terjual:</span>
                                    <b>{row['terjual_raw']}</b>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        c_rel, c_det = st.columns([1.1, 1.9])
                        with c_rel:
                            relevant = st.checkbox(
                                "Relevan",
                                value=True,
                                key=f"rel_{method}_{top_k}_{query_input}_{row['doc_id']}",
                            )
                            relevance_values.append(relevant)
                        with c_det:
                            with st.expander("Detail Bobot"):
                                st.caption(f"Tokens: `{row['tokens']}`")
                                if method.startswith("VSM"):
                                    explanation = vsm_engine.explain_document_score(
                                        query_input, row["doc_id"]
                                    )
                                    if explanation:
                                        st.dataframe(
                                            explanation["table"],
                                            use_container_width=True,
                                            hide_index=True,
                                        )
                                        st.caption(
                                            f"Dot = {explanation['dot_product']} | "
                                            f"||q|| = {explanation['q_norm']} | "
                                            f"||d|| = {explanation['d_norm']}"
                                        )

            live_p_at_k = sum(relevance_values) / len(relevance_values) if relevance_values else 0.0
            with metric_col:
                st.metric(f"Live P@{len(results_df)}", f"{live_p_at_k:.2f}")

# ===========================================================================
# HALAMAN 2: DEMO PREPROCESSING
# ===========================================================================
elif page == "Demo Preprocessing":
    sample_docs = {
        "Input bebas (Custom)": "Promo!! Vacum Cleaner Portable 8 kg Wireless Murah COD",
        "D029 · Sampel korpus": df.loc[df["doc_id"] == "D029", "title"].values[0]
        if "D029" in df["doc_id"].values
        else "",
        "D061 · Sampel korpus": df.loc[df["doc_id"] == "D061", "title"].values[0]
        if "D061" in df["doc_id"].values
        else "",
        "D091 · Sampel korpus": df.loc[df["doc_id"] == "D091", "title"].values[0]
        if "D091" in df["doc_id"].values
        else "",
    }
    selected_sample = st.selectbox("Pilih contoh dokumen atau tulis sendiri", list(sample_docs.keys()))
    raw_input = st.text_area("Teks input", value=sample_docs[selected_sample], height=100)

    if raw_input.strip():
        steps = preprocess_with_steps(raw_input)
        st.markdown("#### Tahapan Transformasi Teks")
        stages = [
            ("01", "Teks Asli", steps["raw"]),
            ("02", "Cleaning & Case Folding", steps["casefolded"]),
            ("03", "Normalisasi Typo & Satuan", steps["normalized"]),
            (f"{len(steps['tokens']):02d}", "Tokenisasi", steps["tokens"]),
            (f"{len(steps['filtered_tokens']):02d}", "Stopword Removal", steps["filtered_tokens"]),
            ("06", "Stemming Sastrawi (Final)", steps["stemmed_tokens"]),
        ]
        for number, label, value in stages:
            with st.container(border=True):
                left, right = st.columns([1.2, 4.8])
                with left:
                    st.caption(f"TAHAP {number}")
                    st.markdown(f"**{label}**")
                with right:
                    st.write(value)

# ===========================================================================
# HALAMAN 3: VALIDASI MODEL
# ===========================================================================
elif page == "Validasi Model":
    st.latex(r"w_{t,d} = (1 + \log_{10}(tf_{t,d})) \times \log_{10}(N / df_t)")
    val_query = st.text_input("Query validasi", value="setrika uap")
    default_ids = [d for d in ["D063", "D024", "D085"] if d in df["doc_id"].values]
    if not default_ids:
        default_ids = df["doc_id"].head(3).tolist()

    selected_doc_ids = st.multiselect(
        "Pilih dokumen uji", options=df["doc_id"].tolist(), default=default_ids
    )
    if val_query.strip() and selected_doc_ids:
        summary_rows = []
        for doc_id in selected_doc_ids:
            explanation = vsm_engine.explain_document_score(val_query, doc_id)
            if not explanation:
                continue
            with st.expander(
                f"{doc_id} · Cosine Score: {explanation['cosine']:.4f}", expanded=True
            ):
                st.write(f"**Judul produk:** {explanation['title']}")
                st.dataframe(explanation["table"], use_container_width=True, hide_index=True)
                st.markdown(
                    f"- **Dot Product (q · d):** `{explanation['dot_product']:.4f}`\n"
                    f"- **Panjang vektor query (||q||):** `{explanation['q_norm']:.4f}`\n"
                    f"- **Panjang vektor dokumen (||d||):** `{explanation['d_norm']:.4f}`\n"
                    f"- **Cosine similarity:** `{explanation['cosine']:.4f}`"
                )
            summary_rows.append(
                {
                    "Doc ID": doc_id,
                    "Judul Produk": explanation["title"][:65] + "...",
                    "Dot Product": explanation["dot_product"],
                    "||q||": explanation["q_norm"],
                    "||d||": explanation["d_norm"],
                    "Skor Sistem": explanation["cosine"],
                }
            )
        if summary_rows:
            st.markdown("#### Ringkasan Perbandingan Skor")
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

# ===========================================================================
# HALAMAN 4: EVALUASI SISTEM
# ===========================================================================
elif page == "Evaluasi Sistem":
    vsm_eval_df, bool_eval_df = run_full_evaluation(df, vsm_engine, bool_engine)

    metrics = st.columns(4)
    metrics[0].metric("VSM · Mean P@5", f"{vsm_eval_df['P@5'].mean():.4f}")
    metrics[1].metric("VSM · MAP@10", f"{vsm_eval_df['AP'].mean():.4f}")
    metrics[2].metric("VSM · MRR", f"{vsm_eval_df['RR'].mean():.4f}")
    metrics[3].metric("Boolean · MAP@10", f"{bool_eval_df['AP'].mean():.4f}")

    st.markdown("#### Hasil Evaluasi per Query · VSM")
    st.dataframe(vsm_eval_df, use_container_width=True, hide_index=True)

    st.markdown("#### Perbandingan Rata-Rata Metrik (VSM vs Boolean)")
    comparison = pd.DataFrame(
        [
            {
                "Model": "VSM (TF-IDF + Cosine)",
                "Mean P@5": round(vsm_eval_df["P@5"].mean(), 4),
                "Mean P@10": round(vsm_eval_df["P@10"].mean(), 4),
                "Mean R@10": round(vsm_eval_df["R@10"].mean(), 4),
                "MAP@10": round(vsm_eval_df["AP"].mean(), 4),
                "MRR": round(vsm_eval_df["RR"].mean(), 4),
            },
            {
                "Model": "Boolean Retrieval",
                "Mean P@5": round(bool_eval_df["P@5"].mean(), 4),
                "Mean P@10": round(bool_eval_df["P@10"].mean(), 4),
                "Mean R@10": round(bool_eval_df["R@10"].mean(), 4),
                "MAP@10": round(bool_eval_df["AP"].mean(), 4),
                "MRR": round(bool_eval_df["RR"].mean(), 4),
            },
        ]
    )
    st.dataframe(comparison, use_container_width=True, hide_index=True)