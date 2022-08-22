import json
import os
import shutil
import textwrap
import glob
import pandas as pd

import datasets
from datasets.utils.download_manager import DownloadManager
from tasks_kogpt.ko_datasets import KoDatasets

_CITATION = """\
@inproceedings{,
  title={KoBEST: Korean Balanced Evaluation of Significant Tasks},
  author={},
  note={},
  year={}
}
"""

_DESCRIPTION = """\
KoBEST, Korean Balanced Evaluation of Significant Tasks
"""


class KoBestFewshotConfig(datasets.BuilderConfig):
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
        super(KoBestFewshotConfig, self).__init__(
            version=datasets.Version("21.07.08", ""), **kwargs
        )
        self.text_features = text_features
        self.label_column = label_column
        self.label_classes = label_classes
        self.data_dir = data_dir
        self.citation = citation
        self.url = url
        self.process_label = process_label


class KoBestFewshotDatasets(datasets.GeneratorBasedBuilder):
    """KoBEST: Korean Balanced Evaluation of Significant Tasks"""

    if os.getenv("SLURM_JOB_ID"):
        SUBTASK_DATASET_DIR = os.path.join(os.getenv("PWD"), "../subtask-dataset")
    else:
        SUBTASK_DATASET_DIR = os.path.join(os.getcwd(), "../subtask-dataset")

    BUILDER_CONFIGS = [
        KoBestFewshotConfig(
            name="kobest_boolq",
            description=textwrap.dedent(
                """\
                BoolQ(Boolean Questions)
                예시문을 주고 이와 관련된 yes/no 질문을 던져 정답을 맞추는지 보는 테스트
                - 0: 예시문에 대한 질문이 거짓임 (false)
                - 1: 예시문에 대한 질문이 참임 (true)
                """
            ),
            text_features={"text": "text"},
            label_classes=[0, 1],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "kobest_boolq", "fewshot"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/kobest_boolq/fewshot",
        ),
        KoBestFewshotConfig(
            name="kobest_copa",
            description=textwrap.dedent(
                """\
                COPA(Choice of Plausible Alternatives)
                예시문과 선택 문장 2개를 제시하고, 예시문의 원인/결과가 어느 것인지 고르는 테스트
                - 0: False. text1의 결과가 text2이다. (=text2의 원인이 text1이다.)
                - 1: True. text1의 결과가 text2가 아니다. (=text2의 원인이 text1이 아니다.)
                """
            ),
            text_features={"text": "text"},
            label_classes=[0, 1],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "kobest_copa", "fewshot"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/kobest_copa/fewshot",
        ),
        KoBestFewshotConfig(
            name="kobest_hellaswag",
            description=textwrap.dedent(
                """\
                HellaSwag
                짧은 글이나 지시사항을 끝맺기에 가장 알맞은 문장을 고르는 테스트
                - 4 개의 문장
                """
            ),
            text_features={"text": "text"},
            label_classes=[0, 1, 2, 3],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "kobest_hellaswag", "fewshot"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/kobest_hellaswag/fewshot",
        ),
        KoBestFewshotConfig(
            name="kobest_nsmc",
            description=textwrap.dedent(
                """\
                NSMC (Naver sentiment movie corpus v1.0)
                주어진 문장의 감정을 Good/Bad로 추론
                - 0: 부정 (negative)
                - 1: 긍정 (positive)
                """
            ),
            text_features={"text": "text"},
            label_classes=[0, 1],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "kobest_nsmc", "fewshot"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/kobest_nsmc/fewshot",
        ),
        KoBestFewshotConfig(
            name="kobest_sentineg",
            description=textwrap.dedent(
                """\
                SentiNeg
                주어진 문장의 감정을 Good/Bad로 추론
                - 0: 부정 (negative)
                - 1: 긍정 (positive)
                """
            ),
            text_features={"text": "text"},
            label_classes=[0, 1],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "kobest_sentineg", "fewshot"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/kobest_sentineg/fewshot",
        ),
        KoBestFewshotConfig(
            name="kobest_wic",
            description=textwrap.dedent(
                """\
                WiC(Word in Context)
                두 문장에 쓰인 다의어 단어가 동일한 의미인지 다른 의미인지를 판단하는 테스트
                - text1: target 단어
                - text2: 문장 1, 문장 2 free-text concatenation
                - 0: False
                - 1: True
                """
            ),
            text_features={"text": "text"},
            label_classes=[0, 1],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "kobest_wic", "fewshot"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/kobest_wic/fewshot",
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
            citation=self.config.citation + "\n" + _CITATION,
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
    for task in KoDatasets.get_tasks("kobest", fewshot=True):
        dataset = KoDatasets.load_dataset(
            task, fewshot=True, download_mode="force_redownload"
        )
        print(dataset)
