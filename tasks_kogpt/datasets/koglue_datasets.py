# coding=utf-8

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
  title={KoGLUE},
  author={},
  note={},
  year={}
}
"""

_DESCRIPTION = """\
KoGLUE
"""


class KoGlueConfig(datasets.BuilderConfig):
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
        """BuilderConfig for KoGLUE.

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
        super(KoGlueConfig, self).__init__(
            version=datasets.Version("21.07.08", ""), **kwargs
        )
        self.text_features = text_features
        self.label_column = label_column
        self.label_classes = label_classes
        self.data_dir = data_dir
        self.citation = citation
        self.url = url
        self.process_label = process_label


class KoGlueDatasets(datasets.GeneratorBasedBuilder):
    """KoGLUE"""

    if os.getenv("SLURM_JOB_ID"):
        SUBTASK_DATASET_DIR = os.path.join(os.getenv("PWD"), "../subtask-dataset")
    else:
        SUBTASK_DATASET_DIR = os.path.join(os.getcwd(), "../subtask-dataset")

    BUILDER_CONFIGS = [
        KoGlueConfig(
            name="cola",
            description=textwrap.dedent(
                """\
                COLA (Corpus of Linguistic Acceptability)
                문법적으로 맞는지 틀린지 판단하는 테스트
                - 0: 문법이 틀린 문장 (unacceptable)
                - 1: 문법이 맞는 문장 (acceptable)
                """
            ),
            text_features={"text": "text"},
            label_classes=[0, 1],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "cola", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/cola/finetune",
        ),
        KoGlueConfig(
            name="kornli",
            description=textwrap.dedent(
                """\
                KorNLI (Korean Natural language inference)
                한 쌍의 문장의 관계를 ‘contradiction’, ‘neutral’, ‘entailment’ 중의 하나로 예측하는 테스트
                - 0: 문법이 틀린 문장 (unacceptable)
                - 1: 문법이 맞는 문장 (acceptable)
                """
            ),
            text_features={"text1": "text1", "text2": "text2"},
            label_classes=[0, 1, 2],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "kornli", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/kornli/finetune",
        ),
        KoGlueConfig(
            name="korsts",
            description=textwrap.dedent(
                """\
                KorSTS (Korean Semantic Textual Similarity Benchmark)
                두 문장의 유사도를 예측하는 테스트
                - 두 문장의 유사도를 0.0에서 1.0 사이의 실수값으로 나타냄
                - 0이 전혀 다른 수준, 1이 완전히 동등한 수준
                """
            ),
            text_features={"text1": "text1", "text2": "text2"},
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "korsts", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/korsts/finetune",
        ),
        KoGlueConfig(
            name="nsmc",
            description=textwrap.dedent(
                """\
                NSMC (Naver sentiment movie corpus v1.0)
                영화 리뷰에 포함된 감정이 긍정인지 부정인지 예측하는 테스트
                - 0: 부정 (negative)
                - 1: 긍정 (positive)
                """
            ),
            text_features={"text": "text"},
            label_classes=[0, 1],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "nsmc", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/nsmc/finetune",
        ),
        KoGlueConfig(
            name="paws",
            description=textwrap.dedent(
                """\
                PAWS (Paraphrase Adversaries from Word Scrambling)
                문장을 바꾸어 말할 때 의미가 원본 문장과 동일한지 여부를 판단하는 binary classification 문제
                - 0: 두 문장을 바꾸어 말할 수 없음 (not paraphrase)
                - 1: 두 문장의 바꾸어 말할 수 있음 (paraphrase)
                """
            ),
            text_features={"text1": "text1", "text2": "text2"},
            label_classes=[0, 1],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "paws", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/paws/finetune",
        ),
        KoGlueConfig(
            name="qpairs",
            description=textwrap.dedent(
                """\
                QPairs (Korean Paraphrase Detection)
                짝 지어진 두 개의 질문이 같은 질문인지 다른 질문인지 예측하는 테스트
                - 0: 두 문장의 의미가 다름 (not the same meaning)
                - 1: 두 문장의 의미가 같음 (the same meaning)
                """
            ),
            text_features={"text1": "text1", "text2": "text2"},
            label_classes=[0, 1],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "qpairs", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/qpairs/finetune",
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
        else:  # regression task
            features["label"] = datasets.Value("float32")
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
    for task in KoDatasets.get_tasks("koglue", fewshot=False):
        dataset = KoDatasets.load_dataset(
            task, fewshot=False, download_mode="force_redownload"
        )
        print(dataset)
