import os
import datasets
import json
import pandas as pd
from collect_metrics import kobest_tasks, koglue_tasks


class KoDatasets(object):
    @staticmethod
    def load_from_jsonl_file(jsonl_filepath: str) -> pd.DataFrame:
        rows = []
        with open(jsonl_filepath, "rt") as f:
            for line in f.readlines():
                rows.append(json.loads(line))
        return pd.DataFrame(rows)

    @staticmethod
    def load_dataset_on_slurm(fewshot: bool, task: str, split=None) -> datasets.Dataset:
        if task.startswith("kobest_"):
            if fewshot:
                from tasks_kogpt.kobest_fewshot_datasets import (
                    KoBestFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.kobest_datasets import KoBestDatasets as dataset_cls
        else:
            if fewshot:
                from tasks_kogpt.koglue_fewshot_datasets import (
                    KoGlueFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.koglue_datasets import KoGlueDatasets as dataset_cls

        dataset_obj = dataset_cls(name=task)
        info = dataset_obj._info()

        split2filepath_dict = dataset_obj.split2filepath_dict()
        df = KoDatasets.load_from_jsonl_file(split2filepath_dict[split])
        return datasets.Dataset.from_pandas(df, info=info, split=split)

    @staticmethod
    def load_dataset(
        task: str, fewshot: bool, datapath: str, n_examples: int = 0
    ) -> datasets.Dataset:
        _split = os.path.basename(datapath).replace(".jsonl", "")
        if n_examples > 0:
            n_half = n_examples // 2
            split = f"{_split}[:{n_half}]+{_split}[-{n_half}:]"
        else:
            split = _split

        if os.getenv("SLURM_JOBID"):  # on slurm
            return KoDatasets.load_dataset_on_slurm(fewshot, task, split=split)
        else:
            prefix = os.getenv("PWD") if os.getenv("SLURM_JOBID") else os.getcwd()
            if task.startswith("kobest_"):
                if fewshot:
                    loader_path = os.path.join(
                        prefix, "tasks_kogpt/kobest_fewshot_datasets.py"
                    )
                else:
                    loader_path = os.path.join(prefix, "tasks_kogpt/kobest_datasets.py")
            else:
                if fewshot:
                    loader_path = os.path.join(
                        prefix, "tasks_kogpt/koglue_fewshot_datasets.py"
                    )
                else:
                    loader_path = os.path.join(prefix, "tasks_kogpt/koglue_datasets.py")
            print("loader_path:", loader_path)
            return datasets.load_dataset(loader_path, task, split=split)


if __name__ == "__main__":
    n_examples = 10
    for task in kobest_tasks + koglue_tasks:
        for fewshot in [True]:
            datapath = "k0.jsonl" if fewshot else "test.jsonl"
            print()
            try:
                print(
                    f"task:{task}, fewshot:{fewshot}, datapath:{datapath}, n_examples:{n_examples}"
                )
                dataset = KoDatasets.load_dataset(task, fewshot, datapath, n_examples)
                print(dataset)
            except Exception as e:
                print(e)
