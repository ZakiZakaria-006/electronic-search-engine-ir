import re
from collections import defaultdict
import pandas as pd
from src.preprocessing import preprocess_text


class BooleanRetrievalEngine:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.N = len(df)
        self.all_doc_indices = set(range(self.N))
        self.inverted_index: dict[str, set[int]] = defaultdict(set)
        self._build_index()

    def _build_index(self):
        for idx, tokens in enumerate(self.df["tokens"]):
            for term in set(tokens):
                self.inverted_index[term].add(idx)

    def _tokenize_boolean_query(self, query: str) -> list[str]:
        raw_parts = re.findall(r"\(|\)|AND|OR|NOT|[^\s()]+", query.strip())
        normalized_parts = []
        for part in raw_parts:
            upper = part.upper()
            if upper in {"AND", "OR", "NOT", "(", ")"}:
                normalized_parts.append(upper)
            else:
                stemmed = preprocess_text(part)
                if stemmed:
                    normalized_parts.extend(stemmed)

        # Sisipkan implisit AND jika dua operand bersebelahan
        final_tokens = []
        operators = {"AND", "OR"}
        for tok in normalized_parts:
            if final_tokens:
                prev = final_tokens[-1]
                prev_is_operand = prev not in operators and prev not in {"NOT", "("}
                curr_is_operand = tok not in operators and tok != ")"
                if prev_is_operand and curr_is_operand:
                    final_tokens.append("AND")
            final_tokens.append(tok)
        return final_tokens

    def _to_postfix(self, tokens: list[str]) -> list[str]:
        precedence = {"OR": 1, "AND": 2, "NOT": 3}
        output = []
        stack = []
        for tok in tokens:
            if tok == "(":
                stack.append(tok)
            elif tok == ")":
                while stack and stack[-1] != "(":
                    output.append(stack.pop())
                if stack and stack[-1] == "(":
                    stack.pop()
            elif tok in precedence:
                while (
                    stack
                    and stack[-1] in precedence
                    and precedence[stack[-1]] >= precedence[tok]
                ):
                    output.append(stack.pop())
                stack.append(tok)
            else:
                output.append(tok)
        while stack:
            output.append(stack.pop())
        return output

    def search(self, query: str, top_k: int = 10) -> tuple[pd.DataFrame, list[str], int]:
        tokens = self._tokenize_boolean_query(query)
        if not tokens:
            return pd.DataFrame(), [], 0

        postfix = self._to_postfix(tokens)
        stack: list[set[int]] = []

        for tok in postfix:
            if tok == "NOT":
                a = stack.pop() if stack else set()
                stack.append(self.all_doc_indices - a)
            elif tok == "AND":
                b = stack.pop() if stack else set()
                a = stack.pop() if stack else set()
                stack.append(a & b)
            elif tok == "OR":
                b = stack.pop() if stack else set()
                a = stack.pop() if stack else set()
                stack.append(a | b)
            else:
                stack.append(set(self.inverted_index.get(tok, set())))

        matched_indices = sorted(stack[-1]) if stack else []
        total_matched = len(matched_indices)
        if total_matched == 0:
            return pd.DataFrame(), tokens, 0

        query_terms = [t for t in tokens if t not in {"AND", "OR", "NOT", "(", ")"}]
        res_df = self.df.iloc[matched_indices].copy()
        res_df["term_cocok"] = res_df["tokens"].apply(
            lambda doc_toks: sum(1 for qt in set(query_terms) if qt in set(doc_toks))
        )
        res_df["score"] = 1.0

        # Urutkan berdasarkan jumlah term cocok, terjual terbanyak, dan rating tertinggi
        res_df = res_df.sort_values(
            by=["term_cocok", "terjual_num", "rating_num"],
            ascending=[False, False, False],
        ).head(top_k)

        return res_df, tokens, total_matched