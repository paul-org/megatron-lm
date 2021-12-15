from typing import List
from tasks_kogpt.eval_utils.text_classification import TextClassificationDataset


class SemiAutoEvalDataset(TextClassificationDataset):
    num_classes = 8 # == |label_classes|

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
            num_classes=SemiAutoEvalDataset.num_classes,
        )

    def template_func(self, row: dict) -> List[str]:
        return [
            self.tokenizer.tokenize(row["text"]) + self.tokenizer.tokenize("<unused0>")
        ]
