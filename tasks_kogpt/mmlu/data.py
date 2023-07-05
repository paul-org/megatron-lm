from typing import Tuple, List
from tasks_kogpt.eval_utils.text_generation import TextGenerationDataset
from tasks_kogpt.eval_utils.text_classification import TextClassificationDataset
from tasks_kogpt.ko_datasets import KoDatasets

# mmlu finetuning
class MMLUDataset(TextGenerationDataset):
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
        )

    def template_func(self, row: dict) -> Tuple[str, int]:
        context = f"{row['question']}\n{row['context']}\n답변:"
        label = row["label"]
        label_start_idx = len(context)
        return (context + label, label_start_idx)


# mmlu fewshot
class MMLUFewshotDataset(TextClassificationDataset):
    num_classes = KoDatasets.num_classes("mmlu", fewshot=True)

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
            num_classes=MMLUFewshotDataset.num_classes,
        )

    def template_func(self, row: dict) -> List[str]:
        return [
            self.tokenizer.tokenize(row["text"]) + self.tokenizer.tokenize("<unused0>")
        ]


if __name__ == "__main__":
    print(MMLUFewshotDataset.num_classes)