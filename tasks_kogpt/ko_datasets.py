import os
import datasets
import json
import pandas as pd
from tasks_kogpt.common import DATSET2TASKS


class KoDatasets(object):
    @staticmethod
    def _load_dataset_on_slurm(
        task: str, fewshot: bool, split: str
    ) -> datasets.Dataset:
        def load_from_jsonl_file(jsonl_filepath: str) -> pd.DataFrame:
            rows = []
            with open(jsonl_filepath, "rt") as f:
                for line in f.readlines():
                    rows.append(json.loads(line))
            return pd.DataFrame(rows)

        if task in DATSET2TASKS["kobest"]:
            if fewshot:
                from tasks_kogpt.datasets.kobest_fewshot_datasets import (
                    KoBestFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.datasets.kobest_datasets import (
                    KoBestDatasets as dataset_cls,
                )
        elif task in DATSET2TASKS["klue"]:
            if fewshot:
                from tasks_kogpt.datasets.klue_fewshot_datasets import (
                    KlueFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.datasets.klue_datasets import (
                    KlueDatasets as dataset_cls,
                )
        elif task in DATSET2TASKS["koglue"]:
            if fewshot:
                from tasks_kogpt.datasets.koglue_fewshot_datasets import (
                    KoGlueFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.datasets.koglue_datasets import (
                    KoGlueDatasets as dataset_cls,
                )
        elif task in DATSET2TASKS["korquad"]:
            if fewshot:
                pass # not implemented
            else:
                from tasks_kogpt.datasets.korquad_datasets import (
                    KorquadDatasets as dataset_cls,
                )
        elif task in DATSET2TASKS["mmlu"]:
            if fewshot:
                from tasks_kogpt.datasets.custom_fewshot_datasets import (
                    CustomFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.datasets.mmlu_datasets import (
                    MMLUDatasets as dataset_cls,
                )
        elif task in DATSET2TASKS["custom"]:
            if fewshot:
                from tasks_kogpt.datasets.custom_fewshot_datasets import (
                    CustomFewshotDatasets as dataset_cls,
                )
            else:
                from tasks_kogpt.datasets.sft_datasets import (
                    SFTDatasets as dataset_cls,
                )
        else:
            raise Exception(
                f"task '{task}' is not defined. please add the task into 'tasks_kogpt/common.py'."
            )

        if not split:
            raise Exception("split must not be empty. set 'train' or 'test' to split")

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
        if task in DATSET2TASKS["kobest"]:
            if fewshot:
                loader_path = f"tasks_kogpt/datasets/kobest_fewshot_datasets.py"
            else:
                loader_path = f"tasks_kogpt/datasets/kobest_datasets.py"
        elif task in DATSET2TASKS["klue"]:
            if fewshot:
                loader_path = f"tasks_kogpt/datasets/klue_fewshot_datasets.py"
            else:
                loader_path = f"tasks_kogpt/datasets/klue_datasets.py"
        elif task in DATSET2TASKS["koglue"]:
            if fewshot:
                loader_path = f"tasks_kogpt/datasets/koglue_fewshot_datasets.py"
            else:
                loader_path = f"tasks_kogpt/datasets/koglue_datasets.py"
        elif task in DATSET2TASKS["korquad"]:
            if fewshot:
                pass # not implemented
            else:
                loader_path = f"tasks_kogpt/datasets/korquad_datasets.py"
        elif task in DATSET2TASKS["mmlu"]:
            if fewshot:
                loader_path = f"tasks_kogpt/datasets/custom_fewshot_datasets.py"
            else:
                loader_path = f"tasks_kogpt/datasets/mmlu_datasets.py"
        elif task in DATSET2TASKS["custom"]:
            if fewshot:
                loader_path = f"tasks_kogpt/datasets/custom_fewshot_datasets.py"
            else:
                loader_path = f"tasks_kogpt/datasets/sft_datasets.py"
        else:
            raise Exception(
                f"task '{task}' is not defined. please add the task into 'tasks_kogpt/common.py'."
            )
        return datasets.load_dataset(
            loader_path, task, split=split, download_mode=download_mode, cache_dir=os.path.expanduser('~')+"/.cache/huggingface"
        )

    @staticmethod
    def load_dataset(
        task: str,
        fewshot: bool,
        split_or_datapath: str = None,
        n_examples: int = 0,
        download_mode="reuse_dataset_if_exists",
    ) -> datasets.Dataset:
        if split_or_datapath:
            if "/" in split_or_datapath:  # split_or_datapath is a filepath
                _split = os.path.basename(split_or_datapath).replace(".jsonl", "")
            else:  # "train" or "test" for finetuning, "test.k0", "test.k1"... for fewshot
                if split_or_datapath.startswith(
                    "train"
                ) or split_or_datapath.startswith("test"):
                    _split = split_or_datapath
                else:
                    raise Exception(
                        "split_or_datapath is invalid. split_or_datapath must be a file path or one of 'train', 'test', 'test.k0', 'test,k1', ..."
                    )

            if n_examples > 0:
                n_half = n_examples // 2
                split = f"{_split}[:{n_half}]+{_split}[-{n_half}:]"
            else:
                split = _split
        else:
            split = None

        return KoDatasets._load_dataset_on_local(
            task, fewshot, split=split, download_mode=download_mode
        )

    @staticmethod
    def get_tasks(dataset_name="kobest", fewshot=False):
        if dataset_name not in ["kobest", "klue", "koglue", "korquad", "mmlu", "sft"]:
            raise Exception(
                f"""dataset_name must be "kobest", "klue", "koglue". but dataset_name='{dataset_name}'"""
            )
        try:
            postfix = "_fewshot" if fewshot else ""
            return datasets.get_dataset_config_names(
                f"tasks_kogpt/datasets/{dataset_name}{postfix}_datasets.py"
            )
        except:
            return []

    @staticmethod
    def num_classes(task: str, fewshot: bool = False):
        if fewshot:
            split = "test.k0"
        else:
            split = "test"
        ds = KoDatasets.load_dataset(task, fewshot, split_or_datapath=split)
        try:
            return len(ds.features["label"].names)  # classification
        except:
            if ds.features["label"].dtype == "string":  # generation
                return 0
            else:  # regression
                return 1


if __name__ == "__main__":
    # force to reload json files in `subtask-dataset`
    for dataset_name in ["kobest", "klue", "koglue"]:
        for fewshot in [False, True]:
            for task in KoDatasets.get_tasks(dataset_name, fewshot):
                print()
                try:
                    print(f"task: {task}, fewshot: {fewshot}")
                    dataset = KoDatasets.load_dataset(
                        task,
                        fewshot,
                        n_examples=0,
                        download_mode="force_redownload",
                    )
                    print(dataset)
                except Exception as e:
                    print(e)
                    exit()
