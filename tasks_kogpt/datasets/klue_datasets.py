import json
import os
import shutil
import textwrap
import pandas as pd

import datasets
from datasets.utils.download_manager import DownloadManager
from tasks_kogpt.ko_datasets import KoDatasets

_CITATION = """\
@misc{park2021klue,
    title={KLUE: Korean Language Understanding Evaluation},
    author={Sungjoon Park and Jihyung Moon and Sungdong Kim and Won Ik Cho and Jiyoon Han and Jangwon Park and Chisung Song and Junseong Kim and Yongsook Song and Taehwan Oh and Joohong Lee and Juhyun Oh and Sungwon Lyu and Younghoon Jeong and Inkwon Lee and Sangwoo Seo and Dongjun Lee and Hyunwoo Kim and Myeonghwa Lee and Seongbo Jang and Seungwon Do and Sunkyoung Kim and Kyungtae Lim and Jongwon Lee and Kyumin Park and Jamin Shin and Seonghyun Kim and Lucy Park and Alice Oh and Jungwoo Ha and Kyunghyun Cho},
    year={2021},
    eprint={2105.09680},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
"""

_DESCRIPTION = """\
Klue, Korean Language Understanding Evaluation
"""


class KlueConfig(datasets.BuilderConfig):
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
        """BuilderConfig for Klue.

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
        super(KlueConfig, self).__init__(
            version=datasets.Version("21.07.08", ""), **kwargs
        )
        self.text_features = text_features
        self.label_column = label_column
        self.label_classes = label_classes
        self.data_dir = data_dir
        self.citation = citation
        self.url = url
        self.process_label = process_label


class KlueDatasets(datasets.GeneratorBasedBuilder):
    """Klue: Korean Balanced Evaluation of Significant Tasks"""

    if os.getenv("SLURM_JOB_ID"):
        SUBTASK_DATASET_DIR = os.path.join(os.getenv("PWD"), "../subtask-dataset")
    else:
        SUBTASK_DATASET_DIR = os.path.join(os.getcwd(), "../subtask-dataset")

    BUILDER_CONFIGS = [
        KlueConfig(
            name="klue_mrc",
            description=textwrap.dedent(
                """\
                Machine Reading Comprehension (MRC)
                지문에서 질문에 대한 정답을 찾기
                - 출처: https://github.com/KLUE-benchmark/KLUE
                """
            ),
            text_features={"question": "question", "context": "context"},
            label_column="answer",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "klue_mrc", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/klue_mrc/finetune",
        ),
        # KlueConfig(
        #     name="klue_ner",
        #     description=textwrap.dedent(
        #         """\
        #         Named Entity Recognition (NER)
        #         텍스트에 포함된 entity를 추출하고, 그 종류를 예측
        #         - label: B-DT(0), I-DT(1), B-LC(2), I-LC(3), B-OG(4), I-OG(5), B-PS(6), I-PS(7), B-QT(8), I-QT(9), B-TI(10), I-TI(11), O(12)
        #         - 출처: https://github.com/KLUE-benchmark/KLUE
        #         """
        #     ),
        #     text_features={"text": "text"},
        #     label_column="ner_tags",
        #     data_dir=os.path.join(SUBTASK_DATASET_DIR, "klue_ner", "finetune"),
        #     citation=textwrap.dedent(""""""),
        #     url="https://github.com/SKT-LSL/subtask-dataset/tree/main/klue_ner/finetune",
        # ),
        KlueConfig(
            name="klue_nli",
            description=textwrap.dedent(
                """\
                Natural Language Inference (NLI)
                한 쌍의 문장의 관계를 ‘contradiction’, ‘neutral’, ‘entailment’ 중의 하나로 예측하는 테스트
                - label: entailment(0), neutral(1), contradiction(2)
                - 출처: https://github.com/KLUE-benchmark/KLUE
                """
            ),
            text_features={"text1": "text1", "text2": "text2"},
            label_classes=[0, 1, 2],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "klue_nli", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/klue_nli/finetune",
        ),
        KlueConfig(
            name="klue_re",
            description=textwrap.dedent(
                """\
                Relation Extraction (RE)
                subject와 object를 추출하고의 관계를 예측
                - label: no_relation(0), org:dissolved(1), org:founded(2), org:place_of_headquarters(3), org:alternate_names(4), org:member_of(5), org:members(6), org:political/religious_affiliation(7), org:product(8), org:founded_by(9),org:top_members/employees(10), org:number_of_employees/members(11), per:date_of_birth(12), per:date_of_death(13), per:place_of_birth(14), per:place_of_death(15), per:place_of_residence(16), per:origin(17), per:employee_of(18), per:schools_attended(19), per:alternate_names(20), per:parents(21), per:children(22), per:siblings(23), per:spouse(24), per:other_family(25), per:colleagues(26), per:product(27), per:religion(28), per:title(29)
                - 출처: [KLUE](https://github.com/KLUE-benchmark/KLUE)
                """
            ),
            text_features={"text1": "text1", "text2": "text2", "text3": "text3"},
            label_classes=list(range(30)),
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "klue_re", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/klue_re/finetune",
        ),
        KlueConfig(
            name="klue_sts",
            description=textwrap.dedent(
                """\
                Semantic Textual Similarity (STS)
                두 문장의 유사도 예측
                - 두 문장의 유사도를 0.0에서 1.0 사이의 실수값으로 나타냄
                - 출처: https://github.com/KLUE-benchmark/KLUE
                """
            ),
            text_features={"text1": "text1", "text2": "text2"},
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "klue_sts", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/klue_sts/Klue_copa/finetune",
        ),
        KlueConfig(
            name="klue_ynat",
            description=textwrap.dedent(
                """\
                YNA(연합뉴스) Topic Classification (TC)
                - label: IT과학(0), 경제(1), 사회(2), 생활문화(3), 세계(4), 스포츠(5), 정치(6)
                - 출처: https://github.com/KLUE-benchmark/KLUE
                """
            ),
            text_features={"text": "text"},
            label_classes=[0, 1, 2, 3, 4, 5, 6],
            label_column="label",
            data_dir=os.path.join(SUBTASK_DATASET_DIR, "klue_ynat", "finetune"),
            citation=textwrap.dedent(""""""),
            url="https://github.com/SKT-LSL/subtask-dataset/tree/main/klue_ynat/finetune",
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
    for task in KoDatasets.get_tasks("klue", fewshot=False):
        dataset = KoDatasets.load_dataset(
            task, fewshot=False, download_mode="force_redownload"
        )
        print(dataset)
