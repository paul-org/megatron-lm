import logging
import os
import pandas as pd
import numpy as np
import datasets
from tasks_kogpt.ko_datasets import KoDatasets
from collections import Counter


def get_classes_rate(dataset):
    class2count = list(Counter(dataset["label_str"]).most_common())
    total = sum([cnt for _, cnt in class2count])
    classs2rate = list(map(lambda x: (x[0], f"{x[1]/total:.2f}"), class2count))
    classs2rate = sorted(classs2rate)
    return classs2rate


def get_tokens_len(dataset, predefined_string_features=["label_str", "context_label"]):
    string_features = [f for f, v in dataset.features.items() if v.dtype == "string"]
    string_features = [
        f for f in string_features if f not in predefined_string_features
    ]
    feature2rate = []
    for f in string_features:
        len_list = list(map(lambda x: len(x.split(" ")), dataset[f]))
        feature2rate.append((f, f"{sum(len_list)/len(len_list):.2f}"))
    return feature2rate


if __name__ == "__main__":
    fewshot = False
    for dataset_name in ["kobest", "klue", "koglue"]:
        stats = []
        for task in KoDatasets.get_tasks(dataset_name):
            for split in ["train", "test"]:
                try:
                    postfix = "_fewshot" if fewshot else ""
                    dataset = datasets.load_dataset(
                        f"tasks_kogpt/datasets/{dataset_name}{postfix}_datasets.py",
                        task,
                        split=split,
                    )
                except:
                    continue

                instances = len(dataset)
                classes_num = (
                    dataset.features["label"].num_classes
                    if hasattr(dataset.features["label"], "num_classes")
                    else 0
                )
                if classes_num > 0:
                    classes_dist = str(dict(get_classes_rate(dataset)))
                else:
                    classes_dist = None

                tokens = get_tokens_len(dataset)
                if len(tokens) > 0:
                    tokens = str(dict(tokens))
                else:
                    tokens = None

                stat = {
                    "task": task,
                    "split": split,
                    "instances": f"{instances:,d}",
                    "classes": f"{classes_num:,d}",
                    "classes distribution": classes_dist,
                    "tokens": tokens,
                }
                stats.append(stat)

        output_filepath = os.path.join(
            "tasks_kogpt/result", f"{dataset_name}.stats.tsv"
        )
        df = pd.DataFrame(stats)
        df.to_csv(output_filepath, sep="\t", index=False, na_rep=np.nan)
        print()
        print(output_filepath)
        print(df)
