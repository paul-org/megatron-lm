from typing import List
from tasks_kogpt.eval_utils.text_classification import TextClassificationDataset


class KlueReDataset(TextClassificationDataset):
    num_classes = 30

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
