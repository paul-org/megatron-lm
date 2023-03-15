import json
import os
import shutil
import textwrap
import pandas as pd

import datasets
from datasets.utils.download_manager import DownloadManager
from tasks_kogpt.ko_datasets import KoDatasets

_CITATION = """\
@inproceedings{,
  title={},
  author={},
  note={},
  year={}
}
"""

_DESCRIPTION = """\
Korean Instruction Datasets
"""


class SftConfig(datasets.BuilderConfig):
    def __init__(
        self,
        text_features,
        label_column,
        data_dir,
        citation,
        url,
        label_classes=None,
        process_label=lambda x: x,
        **kwargs,
    ):
        """BuilderConfig for SFT.

        Args:
          text_features: `dict[string, string]`, map from the name of the feature
            dict for each text field to the name of the column in the tsv file
          label_column: `string`, name of the column in the tsv file corresponding
            to the label
          data_url: `string`, url to download the zip file from
          data_dir: `string`, the path to the folder containing the tsv files in the
            downloaded zip
          citation: `string`, citation for the data set
          url: `string`, url for information about the data set
          label_classes: `list[string]`, the list of classes if the label is
            categorical. If not provided, then the label will be of type
            `datasets.Value('float32')`.
          process_label: `Function[string, any]`, function  taking in the raw value
            of the label and processing it to the form required by the label feature
          **kwargs: keyword arguments forwarded to super.
        """
        super(SftConfig, self).__init__(
            version=datasets.Version("21.07.08", ""), **kwargs
        )
        self.text_features = text_features
        self.label_column = label_column
        self.label_classes = label_classes
        self.data_dir = data_dir
        self.citation = citation
        self.url = url
        self.process_label = process_label


class SFTDatasets(datasets.GeneratorBasedBuilder):
    """SFT: Supervised FineTuning for Instruction model"""

    if os.getenv("SLURM_JOB_ID"):
        SUBTASK_DATASET_DIR = os.path.join(os.getenv("PWD"), "../subtask-dataset")
    else:
        SUBTASK_DATASET_DIR = os.path.join(os.getcwd(), "../subtask-dataset")

    BUILDER_CONFIGS = [
        SftConfig(
            name="sft",
            description=textwrap.dedent(
                """\
                sft datasets for instruction tuning
                """
            ),
            text_features={"text": "text"},
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "sft", "finetune"),
            citation=textwrap.dedent(""""""),
            url="",
        ),
    ]

    def _info(self):
        features = {"id": datasets.Value("int32")}
        for text_feature in self.config.text_features.keys():
            features[text_feature] = datasets.Value("string")

        if self.config.label_classes:  # classification task
            features["label"] = datasets.features.ClassLabel(
                names=self.config.label_classes
            )
            features["label_str"] = datasets.Value("string")
        else:
            if "sts" in self.config.name:  # regression task
                features["label"] = datasets.Value("float32")
            else:  # generation task
                features["label"] = datasets.Value("string")
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(features),
            homepage=self.config.url,
            citation=self.config.citation + "\n" + _CITATION,
        )

    def _split_generators(self, dl_manager: DownloadManager):
        def custom_download(src_path, path):
            shutil.copyfile(src_path, path)

        split2filepath_dict = self.split2filepath_dict()
        dl_dirs = dl_manager.download_custom(split2filepath_dict, custom_download)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "data_file": dl_dirs["train"],
                    "split": "train",
                },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={
                    "data_file": dl_dirs["test"],
                    "split": "test",
                },
            ),
        ]

    def _generate_examples(self, data_file, split):
        def load_from_jsonl_file(jsonl_filepath: str) -> pd.DataFrame:
            rows = []
            with open(jsonl_filepath, "rt") as f:
                for line in f.readlines():
                    rows.append(json.loads(line))
            return pd.DataFrame(rows)

        df: pd.DataFrame = load_from_jsonl_file(data_file)
        for _, row in df.iterrows():
            yield row["id"], row.to_dict()

    def split2filepath_dict(self):
        split2filename = {"train": "train.jsonl", "test": "test.jsonl"}

        return {
            key: os.path.join(self.config.data_dir, filename)
            for key, filename in split2filename.items()
        }


if __name__ == "__main__":
    # force to reload json files in `subtask-dataset`
    for task in KoDatasets.get_tasks("sft", fewshot=False):
        dataset = KoDatasets.load_dataset(
            task, fewshot=False, download_mode="force_redownload"
        )
        print(dataset)
