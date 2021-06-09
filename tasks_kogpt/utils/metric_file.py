from typing import List, OrderedDict
import pandas as pd
import numpy as np
import os


class MetricFile(object):
    columns = [
        "task",
        "type",  # fewshot, finetune, evaluate
        "dataset",  # for ppl evaluation
        "epoch",  # finetune>0, else=0
        "fewshot-k",  # fewshot>=0, else=None
        "accuracy",  # percent
        "precision",  # percent
        "recall",  # percent
        "f1",  # percent
        "pearson",  # corr.
        "spearman",  # corr.
    ]

    def __init__(
        self,
        tsv_filepath: str,
        sep="\t",
        float_format="%.2f",
        columns: List[str] = columns,
        na_rep="nan",
    ):
        self.tsv_filepath = tsv_filepath
        self.sep = sep
        self.float_format = float_format
        self.columns = columns
        self.na_rep = na_rep
        if os.path.exists(self.tsv_filepath):
            self.df = pd.read_csv(
                self.tsv_filepath, sep=self.sep, na_values=["", self.na_rep]
            )
        else:
            self.df = pd.DataFrame(columns=columns)

    @staticmethod
    def get_type(args):
        if args.fewshot:
            if args.fewshot_k == 0:
                return "zeroshot"
            else:
                return "fewshot"
        else:
            if args.epochs == 0:
                return "evaluate"
            else:
                return "finetune"

    def append_to_tsv(self, row: OrderedDict or pd.DataFrame):

        df = self.df.append(row, ignore_index=True)
        df = df.replace("", np.nan)
        os.makedirs(os.path.dirname(self.tsv_filepath), exist_ok=True)
        df = df.fillna(np.nan)
        df.to_csv(
            self.tsv_filepath,
            columns=self.columns,
            sep=self.sep,
            float_format=self.float_format,
            index=False,
            na_rep=self.na_rep,
        )
