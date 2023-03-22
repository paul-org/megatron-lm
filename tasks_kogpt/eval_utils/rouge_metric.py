from tasks_kogpt.eval_utils.rouge_score import Rouge

class RougeScorer:
    def __init__(self, use_tokenizer=False):
        self.rouge_evaluator = Rouge(
            metrics=["rouge-n", "rouge-l"],
            max_n=2,
            limit_length=True,
            length_limit=1000,
            length_limit_type="words",
            use_tokenizer=use_tokenizer,
            apply_avg=True,
            apply_best=False,
            alpha=0.5,  # Default F1_score
            weight_factor=1.2,
        )

    def compute_rouge(self, predictions, references):
        scores = self.rouge_evaluator.get_scores(predictions, references)
        '''
        Example:
        ```
        python
        >>> from rouge_metric import RougeScorer
        >>> rouge = RougeScorer()
        >>> rouge.compute_rouge('안녕','안녕하세요')
        {'rouge-1': {'f': 0.5714285714285715, 'p': 1.0, 'r': 0.4}, 'rouge-2': {'f': 0.4, 'p': 1.0, 'r': 0.25}, 'rouge-l': {'f': 0.5714285714285715, 'p': 1.0, 'r': 0.4}}
        >>> rouge.compute_rouge('안녕','안녕하세요')['rouge-l']
        {'f': 0.5714285714285715, 'p': 1.0, 'r': 0.4}
        >>> rouge.compute_rouge('안녕','안녕하세요')['rouge-l'][f']
        >>> rouge.compute_rouge('안녕','안녕하세요')['rouge-l']['f']
        0.5714285714285715
        ```
        '''
        return scores

    def format_rouge_scores(self, scores):
    	return "{:.3f},{:.3f},{:.3f}".format(
            scores["rouge-1"]["f"],
            scores["rouge-2"]["f"],
            scores["rouge-l"]["f"],
        )
