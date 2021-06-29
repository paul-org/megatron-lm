from typing import List
from tasks_kogpt.eval_utils.text_classification import TextClassificationDataset


class KoBestHellaSwagDataset(TextClassificationDataset):
    num_classes = 4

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
            num_classes=KoBestHellaSwagDataset.num_classes,
        )

    def template_func(self, row: dict) -> List[str]:
        return [
            self.tokenizer.tokenize(row["text"]) + self.tokenizer.tokenize("<unused0>")
        ]
