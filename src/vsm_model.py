import math
from collections import Counter
import numpy as np
import pandas as pd
from src.preprocessing import preprocess_text


class VSMSearchEngine:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.N = len(df)
        self.doc_tf: list[Counter] = [Counter(toks) for toks in df["tokens"]]
        self.df_counts: Counter = Counter()
        for tf_counter in self.doc_tf:
            for term in tf_counter.keys():
                self.df_counts[term] += 1

        self.idf: dict[str, float] = {
            term: math.log10(self.N / df_val)
            for term, df_val in self.df_counts.items()
            if df_val > 0
        }

        self.doc_weights: list[dict[str, float]] = []
        self.doc_norms: np.ndarray = np.zeros(self.N, dtype=float)
        self._build_vectors()

    def _build_vectors(self):
        for idx, tf_counter in enumerate(self.doc_tf):
            weights = {}
            sq_sum = 0.0
            for term, tf in tf_counter.items():
                if tf > 0 and term in self.idf:
                    w = (1.0 + math.log10(tf)) * self.idf[term]
                    weights[term] = w
                    sq_sum += w * w
            self.doc_weights.append(weights)
            self.doc_norms[idx] = math.sqrt(sq_sum)

    def _query_vector(self, query_tokens: list[str]) -> tuple[dict[str, float], float]:
        q_tf = Counter(query_tokens)
        q_weights = {}
        sq_sum = 0.0
        for term, tf in q_tf.items():
            if tf > 0 and term in self.idf:
                w = (1.0 + math.log10(tf)) * self.idf[term]
                q_weights[term] = w
                sq_sum += w * w
        return q_weights, math.sqrt(sq_sum)

    def search(self, query: str, top_k: int = 10) -> tuple[pd.DataFrame, list[str], int]:
        q_tokens = preprocess_text(query)
        if not q_tokens:
            return pd.DataFrame(), [], 0

        q_weights, q_norm = self._query_vector(q_tokens)
        if q_norm == 0.0:
            return pd.DataFrame(), q_tokens, 0

        scores = np.zeros(self.N, dtype=float)
        matched_terms_count = np.zeros(self.N, dtype=int)
        unique_q_terms = set(q_weights.keys())

        for idx in range(self.N):
            d_norm = self.doc_norms[idx]
            if d_norm == 0.0:
                continue
            d_weights = self.doc_weights[idx]
            dot = 0.0
            overlap = 0
            for term, qw in q_weights.items():
                if term in d_weights:
                    dot += qw * d_weights[term]
                    overlap += 1
            if dot > 0.0:
                scores[idx] = dot / (q_norm * d_norm)
                matched_terms_count[idx] = overlap

        matched_indices = np.where(scores > 0)[0]
        total_matched = len(matched_indices)
        if total_matched == 0:
            return pd.DataFrame(), q_tokens, 0

        res_df = self.df.iloc[matched_indices].copy()
        res_df["score"] = np.round(scores[matched_indices], 4)
        res_df["score_exact"] = scores[matched_indices]
        res_df["term_cocok"] = matched_terms_count[matched_indices]
        res_df["total_q_terms"] = len(unique_q_terms)

        # Aturan ranking + tie-breaking sesuai notebook
        res_df = res_df.sort_values(
            by=["score_exact", "term_cocok", "terjual_num", "rating_num"],
            ascending=[False, False, False, False],
        ).head(top_k)

        return res_df, q_tokens, total_matched

    def explain_document_score(self, query: str, doc_id: str) -> dict:
        """Menghasilkan rincian perhitungan TF, IDF, Bobot, Dot Product, dan Cosine untuk validasi."""
        matches = self.df.index[self.df["doc_id"] == doc_id].tolist()
        if not matches:
            return {}
        idx = matches[0]
        q_tokens = preprocess_text(query)
        q_tf = Counter(q_tokens)
        d_tf = self.doc_tf[idx]
        q_weights, q_norm = self._query_vector(q_tokens)
        d_weights = self.doc_weights[idx]
        d_norm = self.doc_norms[idx]

        all_terms = list(dict.fromkeys(list(q_tf.keys()) + list(d_tf.keys())))
        rows = []
        dot_product = 0.0
        for term in all_terms:
            tf_q = q_tf.get(term, 0)
            tf_d = d_tf.get(term, 0)
            df_t = self.df_counts.get(term, 0)
            idf_t = self.idf.get(term, 0.0)
            w_q = q_weights.get(term, 0.0)
            w_d = d_weights.get(term, 0.0)
            prod = w_q * w_d
            dot_product += prod
            rows.append(
                {
                    "Term": term,
                    "tf(t,q)": tf_q,
                    "tf(t,d)": tf_d,
                    "df(t)": df_t,
                    "IDF": round(idf_t, 4),
                    "W(t,q)": round(w_q, 4),
                    "W(t,d)": round(w_d, 4),
                    "W(q)*W(d)": round(prod, 4),
                }
            )

        cosine = dot_product / (q_norm * d_norm) if (q_norm * d_norm) > 0 else 0.0
        return {
            "doc_id": doc_id,
            "title": self.df.loc[idx, "title"],
            "tokens": self.df.loc[idx, "tokens"],
            "table": pd.DataFrame(rows),
            "dot_product": round(dot_product, 4),
            "q_norm": round(q_norm, 4),
            "d_norm": round(d_norm, 4),
            "cosine": round(cosine, 4),
        }