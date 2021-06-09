from tasks_kogpt.eval_utils.question_answering import QuestionAnsweringDataset


class KoBestBoolQDataset(QuestionAnsweringDataset):
    num_classes = 2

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
            num_classes=KoBestBoolQDataset.num_classes,
        )
