import os
import datasets
import json
import pandas as pd
from tasks_kogpt.collect_metrics import kobest_tasks, klue_tasks, koglue_tasks


class KoDatasets(object):
    @staticmethod
    def _load_dataset_on_slurm(
        task: str, fewshot: bool, split: str = None
    ) -> datasets.Dataset:
        def load_from_jsonl_file(jsonl_filepath: str) -> pd.DataFrame:
            rows = []
            with open(jsonl_filepath, "rt") as f:
                for line in f.readlines():
                    rows.append(json.loads(line))
            return pd.DataFrame(rows)

        if task.startswith("kobest_"):
            if fewshot:
                from tasks_kogpt.datasets.kobest_fewshot_datasets import (
                    KoBestFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.datasets.kobest_datasets import (
                    KoBestDatasets as dataset_cls,
                )
        elif task.startswith("klue_"):
            if fewshot:
                from tasks_kogpt.datasets.klue_fewshot_datasets import (
                    KlueFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.datasets.klue_datasets import (
                    KlueDatasets as dataset_cls,
                )
        else:
            if fewshot:
                from tasks_kogpt.datasets.koglue_fewshot_datasets import (
                    KoGlueFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.datasets.koglue_datasets import (
                    KoGlueDatasets as dataset_cls,
                )

        dataset_obj = dataset_cls(name=task)
        info = dataset_obj._info()

        split2filepath_dict = dataset_obj.split2filepath_dict()
        df = load_from_jsonl_file(split2filepath_dict[split])
        return datasets.Dataset.from_pandas(df, info=info, split=split)

    @staticmethod
    def _load_dataset_on_local(
        task: str,
        fewshot: bool,
        split: str = None,
        download_mode="reuse_dataset_if_exists",
    ) -> datasets.Dataset:
        if task.startswith("kobest_"):
            if fewshot:
                loader_path = f"tasks_kogpt/datasets/kobest_fewshot_datasets.py"
            else:
                loader_path = f"tasks_kogpt/datasets/kobest_datasets.py"
        elif task.startswith("klue_"):
            if fewshot:
                loader_path = f"tasks_kogpt/datasets/klue_fewshot_datasets.py"
            else:
                loader_path = f"tasks_kogpt/datasets/klue_datasets.py"
        else:
            if fewshot:
                loader_path = f"tasks_kogpt/datasets/koglue_fewshot_datasets.py"
            else:
                loader_path = f"tasks_kogpt/datasets/koglue_datasets.py"
        return datasets.load_dataset(
            loader_path, task, split=split, download_mode=download_mode
        )

    @staticmethod
    def load_dataset(
        task: str,
        fewshot: bool,
        datapath: str,
        n_examples: int = 0,
        download_mode="reuse_dataset_if_exists",
    ) -> datasets.Dataset:
        _split = os.path.basename(datapath).replace(".jsonl", "")
        if n_examples > 0:
            n_half = n_examples // 2
            split = f"{_split}[:{n_half}]+{_split}[-{n_half}:]"
        else:
            split = _split

        if os.getenv("SLURM_JOBID"):
            return KoDatasets._load_dataset_on_slurm(task, fewshot, split=split)
        else:
            return KoDatasets._load_dataset_on_local(
                task, fewshot, split=split, download_mode=download_mode
            )


if __name__ == "__main__":
    n_examples = 10
    for task in kobest_tasks + klue_tasks + koglue_tasks:
        for fewshot in [False, True]:
            datapath = "test.k0.jsonl" if fewshot else "test.jsonl"
            print()
            try:
                print(
                    f"task:{task}, fewshot:{fewshot}, datapath:{datapath}, n_examples:{n_examples}"
                )
                dataset = KoDatasets.load_dataset(
                    task, fewshot, datapath, n_examples, download_mode="force_redownload"
                )
                print(dataset)
            except Exception as e:
                print(e)
