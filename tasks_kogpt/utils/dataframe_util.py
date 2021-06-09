from typing import List, OrderedDict
import pandas as pd
import numpy as np
import json
import os


class DataframeUtil(object):
    columns = [
        "task",
        "corpus",  # for ppl evaluation
        "epochs",  # finetune>0, else=0
        "fewshot-k",  # fewshot>=0, else=None
        "accuracy",  # percent
        "precision",  # percent
        "recall",  # percent
        "f1",  # percent
        "pearson",  # corr.
        "spearman",  # corr.
    ]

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
                rows.append(json.loads(line))
        return pd.DataFrame(rows)

    @staticmethod
    def append_to_tsv(
        row: OrderedDict or pd.DataFrame,
        tsv_filepath: str,
        sep="\t",
        float_format="%.2f",
        columns: List[str] = columns,
    ):
        if os.path.exists(tsv_filepath):
            df = pd.read_csv(tsv_filepath, sep=sep, na_values=["", "nan"])
        else:
            if isinstance(row, OrderedDict):
                df = pd.DataFrame(columns=columns)
            elif isinstance(row, pd.DataFrame):
                df = pd.DataFrame()
            else:
                raise NotImplementedError

        df = df.append(row, ignore_index=True)
        df = df.replace("", np.nan)
        os.makedirs(os.path.dirname(tsv_filepath), exist_ok=True)
        df = df.fillna(np.nan)
        df.to_csv(
            tsv_filepath,
            columns=columns,
            sep=sep,
            float_format=float_format,
            index=False,
            na_rep="nan",
        )
