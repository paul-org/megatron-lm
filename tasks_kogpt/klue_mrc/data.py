from typing import Tuple
from tasks_kogpt.eval_utils.text_generation import TextGenerationDataset
from tasks_kogpt.ko_datasets import KoDatasets


class KlueMrcQDataset(TextGenerationDataset):
    num_classes = KoDatasets.num_classes("klue_mrc")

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
        context = f"{row['context']}\n질문:{row['question']}\n답변:"
        label = row["label"].split("[SEP]")[
            0
        ]  # get longest answer from answers sequence concatenated with [SEP]
        label_start_idx = len(context)
        return (context + label, label_start_idx)


if __name__ == "__main__":
    print(KlueMrcQDataset.num_classes)
