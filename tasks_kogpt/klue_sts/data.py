from typing import List
from tasks_kogpt.eval_utils.text_similarity import TextSimilarityDataset
from tasks_kogpt.ko_datasets import KoDatasets


class KlueSTSDataset(TextSimilarityDataset):
    num_classes = KoDatasets.num_classes("klue_sts")

    def __init__(
        self,
        dataset_name,
        datapath,
        tokenizer,
        max_seq_length,
        is_train,
    ):
        super().__init__(
            dataset_name,
            datapath,
            tokenizer,
            max_seq_length=max_seq_length,
            num_classes=KlueSTSDataset.num_classes,
            is_train=is_train,
        )

    def template_func(self, row: dict) -> List[str]:
        if self.is_train:
            return [
                self.tokenizer.tokenize(row["text1"])
                + self.tokenizer.tokenize("<unused0>")
                + self.tokenizer.tokenize(row["text2"])
                + self.tokenizer.tokenize("<unused1>"),
                self.tokenizer.tokenize(row["text2"])
                + self.tokenizer.tokenize("<unused0>")
                + self.tokenizer.tokenize(row["text1"])
                + self.tokenizer.tokenize("<unused1>"),
            ]
        else:
            return [
                self.tokenizer.tokenize(row["text1"])
                + self.tokenizer.tokenize("<unused0>")
                + self.tokenizer.tokenize(row["text2"])
                + self.tokenizer.tokenize("<unused1>"),
            ]


if __name__ == "__main__":
    print(KlueSTSDataset.num_classes)
