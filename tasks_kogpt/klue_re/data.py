from typing import List
from tasks_kogpt.eval_utils.text_classification import TextClassificationDataset
from tasks_kogpt.ko_datasets import KoDatasets


class KlueReDataset(TextClassificationDataset):
    num_classes = KoDatasets.num_classes("klue_re")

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
            num_classes=KlueReDataset.num_classes,
        )

    def template_func(self, row: dict) -> List[str]:
        return [
            self.tokenizer.tokenize(row["text1"])
            + self.tokenizer.tokenize("<unused0>")
            + self.tokenizer.tokenize(row["text2"])
            + self.tokenizer.tokenize("<unused1>")
            + self.tokenizer.tokenize(row["text3"])
            + self.tokenizer.tokenize("<unused2>")
        ]


if __name__ == "__main__":
    print(KlueReDataset.num_classes)
