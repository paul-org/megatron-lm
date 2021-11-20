from typing import List
from tasks_kogpt.eval_utils.text_classification import TextClassificationDataset
from tasks_kogpt.ko_datasets import KoDatasets


class KlueYnatDataset(TextClassificationDataset):
    num_classes = KoDatasets.num_classes("klue_ynat")

    def __init__(
        self,
        dataset_name,
        datapath,
        tokenizer,
        max_seq_length,
    ):
        super().__init__(
            dataset_name,
            datapath,
            tokenizer,
            max_seq_length=max_seq_length,
            num_classes=KlueYnatDataset.num_classes,
        )

    def template_func(self, row: dict) -> List[str]:
        return [
            self.tokenizer.tokenize(row["text"]) + self.tokenizer.tokenize("<unused0>")
        ]


if __name__ == "__main__":
    print(KlueYnatDataset.num_classes)
