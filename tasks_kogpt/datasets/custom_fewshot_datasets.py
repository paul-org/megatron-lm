import json
import os
import shutil
import textwrap
import glob
import pandas as pd

import datasets
from datasets.utils.download_manager import DownloadManager
from tasks_kogpt.ko_datasets import KoDatasets


_DESCRIPTION = """\
Custom tasks
"""


class CustomFewshotConfig(datasets.BuilderConfig):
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
        """BuilderConfig for KoBEST.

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
        super(CustomFewshotConfig, self).__init__(
            version=datasets.Version("23.04.13", ""), **kwargs
        )
        self.text_features = text_features
        self.label_column = label_column
        self.label_classes = label_classes
        self.data_dir = data_dir
        self.citation = citation
        self.url = url
        self.process_label = process_label


class CustomFewshotDatasets(datasets.GeneratorBasedBuilder):
    """Custom tasks"""

    if os.getenv("SLURM_JOB_ID"):
        SUBTASK_DATASET_DIR = os.path.join(os.getenv("PWD"), "../subtask-dataset")
    else:
        SUBTASK_DATASET_DIR = os.path.join(os.getcwd(), "../subtask-dataset")

    BUILDER_CONFIGS = [
        CustomFewshotConfig(
            name="mmlu",
            description=textwrap.dedent(
                """
                MMLU
                모델의 멀티태스크 정확도를 측정하는 테스트. 수학, 역사, 상식, 법률 등의 주제를 포함. MMLU를 잘하려면 모델이 해박한 상식을 갖추고 문제를 해결할 능력이 있어야 한다
                """
            ),
            text_features={"text": "text"},
            label_classes=[1, 2, 3, 4, 5],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "mmlu", "fewshot"),
            citation=textwrap.dedent(""""""),
            url="https://gitlab.tde.sktelecom.com/GLMMODEL/subtask-dataset/mmlu/fewshot",
        ),
    ]

    def _info(self):
        features = {
            "id": datasets.Value("int32"),
            "org_id": datasets.Value("int32"),
            "label": datasets.features.ClassLabel(names=self.config.label_classes),
            "context_label": datasets.features.ClassLabel(
                names=self.config.label_classes
            ),
            "label_str": datasets.Value("string"),
            "label_start_idx": datasets.Value("int32"),
        }
        for text_feature in self.config.text_features.keys():
            features[text_feature] = datasets.Value("string")
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(features),
            homepage=self.config.url,
            citation="",
        )

    def _split_generators(self, dl_manager: DownloadManager):
        def custom_download(src_path, path):
            shutil.copyfile(src_path, path)

        split2filepath_dict = self.split2filepath_dict()
        dl_dirs = dl_manager.download_custom(split2filepath_dict, custom_download)
        return [
            datasets.SplitGenerator(
                name=key,
                gen_kwargs={
                    "data_file": dl_dirs[key],
                    "split": key,
                },
            )
            for key in split2filepath_dict.keys()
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
        def filepath2key(filepath):
            # (e.g) "path/to/test.k0.jsonl" -> "test.k0"
            return os.path.basename(filepath).replace(".jsonl", "")

        file_list = sorted(glob.glob(f"{self.config.data_dir}/test.k*.jsonl"))
        return {filepath2key(filepath): filepath for filepath in file_list}


if __name__ == "__main__":
    # force to reload json files in `subtask-dataset`
    for task in KoDatasets.get_tasks("custom", fewshot=True):
        dataset = KoDatasets.load_dataset(
            task, fewshot=True, download_mode="force_redownload"
        )
        print(dataset)
