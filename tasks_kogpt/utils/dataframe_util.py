import pandas as pd
import json
import ast

class DataframeUtil(object):
    @staticmethod
    def save_to_jsonl_file(df: pd.DataFrame, jsonl_filapth: str):
        with open(jsonl_filapth, "wt") as out_f:
            for _, row in df.iterrows():
                line = json.dumps(row.to_dict(), ensure_ascii=False)
                out_f.write(line)
                out_f.write("\n")

    @staticmethod
    def load_from_jsonl_file(jsonl_filepath: str) -> pd.DataFrame:
        rows = []
        with open(jsonl_filepath, "rt") as f:
            for line in f.readlines():
                rows.append(ast.literal_eval(line))
        return pd.DataFrame(rows)
