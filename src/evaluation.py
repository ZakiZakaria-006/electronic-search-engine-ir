import pandas as pd

BENCHMARK_QUERIES = [
    {"id": "Q01", "query": "pompa galon elektrik", "keywords": ["pompa", "galon"]},
    {"id": "Q02", "query": "setrika uap", "keywords": ["setrika", "uap"]},
    {"id": "Q03", "query": "kamera cctv wifi", "keywords": ["cctv"]},
    {"id": "Q04", "query": "stop kontak kabel", "keywords": ["stop", "kontak"]},
    {"id": "Q05", "query": "vacuum cleaner mobil", "keywords": ["vacuum"]},
    {"id": "Q06", "query": "timbangan badan digital", "keywords": ["timbangan"]},
    {"id": "Q07", "query": "kipas angin portable", "keywords": ["kipas"]},
    {"id": "Q08", "query": "rice cooker mini", "keywords": ["rice", "cooker"]},
    {"id": "Q09", "query": "blender portable", "keywords": ["blender"]},
    {"id": "Q10", "query": "lampu led emergency", "keywords": ["lampu"]},
    {"id": "Q11", "query": "mesin cuci mini", "keywords": ["mesin", "cuci"]},
    {"id": "Q12", "query": "hair dryer", "keywords": ["hair", "dryer"]},
    {"id": "Q13", "query": "humidifier diffuser", "keywords": ["humidifier"]},
]


def _get_relevant_doc_ids(df: pd.DataFrame, keywords: list[str]) -> set[str]:
    relevant = set()
    for _, row in df.iterrows():
        toks = set(row["tokens"])
        if all(kw in toks for kw in keywords):
            relevant.add(row["doc_id"])
    return relevant


def compute_metrics_for_ranking(ranked_doc_ids: list[str], relevant_ids: set[str]) -> dict:
    if not relevant_ids:
        return {"P@5": 0.0, "P@10": 0.0, "R@10": 0.0, "AP": 0.0, "RR": 0.0}

    top5 = ranked_doc_ids[:5]
    top10 = ranked_doc_ids[:10]

    rel_in_5 = sum(1 for d in top5 if d in relevant_ids)
    rel_in_10 = sum(1 for d in top10 if d in relevant_ids)

    p_at_5 = rel_in_5 / 5.0
    p_at_10 = rel_in_10 / 10.0
    r_at_10 = rel_in_10 / len(relevant_ids)

    # Reciprocal Rank (RR)
    rr = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_ids:
            rr = 1.0 / rank
            break

    # Average Precision (AP) pada top-10
    hits = 0
    sum_prec = 0.0
    for rank, doc_id in enumerate(top10, start=1):
        if doc_id in relevant_ids:
            hits += 1
            sum_prec += hits / rank
    ap = sum_prec / min(len(relevant_ids), 10)

    return {
        "P@5": round(p_at_5, 4),
        "P@10": round(p_at_10, 4),
        "R@10": round(r_at_10, 4),
        "AP": round(ap, 4),
        "RR": round(rr, 4),
    }


def run_full_evaluation(df: pd.DataFrame, vsm_engine, bool_engine) -> tuple[pd.DataFrame, pd.DataFrame]:
    vsm_rows = []
    bool_rows = []

    for item in BENCHMARK_QUERIES:
        rel_ids = _get_relevant_doc_ids(df, item["keywords"])

        vsm_res, _, _ = vsm_engine.search(item["query"], top_k=10)
        vsm_ids = vsm_res["doc_id"].tolist() if not vsm_res.empty else []
        vsm_m = compute_metrics_for_ranking(vsm_ids, rel_ids)
        vsm_rows.append({"ID": item["id"], "Query": item["query"], "Total Relevan": len(rel_ids), **vsm_m})

        bool_res, _, _ = bool_engine.search(item["query"], top_k=10)
        bool_ids = bool_res["doc_id"].tolist() if not bool_res.empty else []
        bool_m = compute_metrics_for_ranking(bool_ids, rel_ids)
        bool_rows.append({"ID": item["id"], "Query": item["query"], "Total Relevan": len(rel_ids), **bool_m})

    return pd.DataFrame(vsm_rows), pd.DataFrame(bool_rows)