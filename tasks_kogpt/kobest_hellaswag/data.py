from typing import List
from tasks_kogpt.eval_utils.multiple_choice import MultipleChoiceDataset
from tasks_kogpt.eval_utils.text_classification import TextClassificationDataset
from tasks_kogpt.ko_datasets import KoDatasets
class KoBestHellaSwagDataset(TextClassificationDataset):
    num_classes = KoDatasets.num_classes("kobest_hellaswag")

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

class KoBestHellaSwagFinetuneDataset(MultipleChoiceDataset):
    num_classes = KoDatasets.num_classes("kobest_hellaswag")

    def __init__(
        self,
        dataset_name,
        datapath,
        tokenizer,
        max_seq_length,
    ):
        super().__init__(
            dataset_name,
            [datapath],
            tokenizer,
            max_seq_length=max_seq_length,
            max_qa_length=max_seq_length,
            num_classes=KoBestHellaSwagFinetuneDataset.num_classes,
        )

    def template_func(self, row: dict) -> List[str]:
        return [
            self.tokenizer.tokenize(row["text"]) + self.tokenizer.tokenize("<unused0>")
        ]


if __name__ == "__main__":
    print(KoBestHellaSwagDataset.num_classes)
