from typing import List, OrderedDict
import pandas as pd
import numpy as np
import os


class MetricFile(object):
    columns = [
        "model",  # model name. same as metric file name
        "task",  # nsmc, cola, ...
        "task_type",  # finetune, evaluate, zeroshot, fewshot
        "dataset",  # for ppl evaluation
        "epoch",  # finetune>0, else=0
        "fewshot-k",  # fewshot>=0, else=None
        "total",  # the number of total samples
        "correct",  # the number of correct answers
        "accuracy",  # for classification tasks
        "precision",  # for classification tasks
        "recall",  # for classification tasks
        "f1",  # for classification tasks
        "pearson",  # for similarity tasks
        "spearman",  # for similarity tasks
    ]

    def __init__(
        self,
        tsv_filepath: str,
        sep="\t",
        float_format="%.2f",
        columns: List[str] = columns,
        na_rep="nan",
    ):
        self.model_name = (
            os.path.basename(tsv_filepath).replace(".tsv", "").split(".", maxsplit=1)[1]
        )  # remove job id
        self.tsv_filepath = tsv_filepath
        self.sep = sep
        self.float_format = float_format
        self.columns = columns
        self.na_rep = na_rep
        self.df = pd.DataFrame(columns=columns)
        if os.path.exists(self.tsv_filepath):
            try:
                self.df = pd.read_csv(
                    self.tsv_filepath, sep=self.sep, na_values=["", self.na_rep]
                )
            except:
                pass

    @staticmethod
    def get_task_type(args):
        if args.fewshot:
            if args.gen_based_eval:
                return "fewshot_gen"
            else:
                return "fewshot"
        else:
            return "finetune"

    def append_to_tsv(self, row: OrderedDict or pd.DataFrame):
        df = pd.concat([self.df, pd.DataFrame([row])])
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


if __name__ == "__main__":
    tsv_filepath = "./tasks_kogpt/result/2021-06-22/korsts/965.125M.0.1.6.tsv"
    print(MetricFile(tsv_filepath).model_name)
