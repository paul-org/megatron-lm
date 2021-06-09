from tasks_kogpt.eval_utils.text_similarity import TextSimilarityDataset


class KorSTSDataset(TextSimilarityDataset):
    num_classes = 1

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
            num_classes=KorSTSDataset.num_classes,
        )
