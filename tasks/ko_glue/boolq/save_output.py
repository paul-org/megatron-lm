import torch
import csv


def main(datapath: str = './subtask-dataset/glue/Test_BoolQ.tsv',
         predpath: str = './outputs/predictions_boolq_metric.pt',
         savepath: str = './outputs/Test_BoolQ.tsv'):

    target_idx = 5
    round_digit = 3

    with open(datapath, "r", encoding="utf-8") as f:
        lines = []
        for line in f:
            lines.append(line.strip())

    pred_model = torch.load(predpath)

    with open(savepath, "w") as f:
        for (i, line) in enumerate(lines):
            line = line.split('\t')
            if i == 0:
                line.extend(['pr0', 'pr1', 'pred', 'correct'])
            else:
                model_idx = pred_model[0][1][2].index(i - 1)
                pred_0 = pred_model[0][1][0][model_idx][0]
                pred_1 = pred_model[0][1][0][model_idx][1]
                pred_class = str(int(pred_0 < pred_1))

                # pred 0
                line.append(str(round(pred_0, round_digit)))
                # pred 1
                line.append(str(round(pred_1, round_digit)))
                # data label == model label
                assert str(line[target_idx]) == str(pred_model[0][1][1][model_idx])
                # pred
                line.append(str(pred_class))
                # correct
                line.append(str(1 if pred_class == str(line[target_idx]) else 0))

            f.write("\t".join(line) + '\n')


if __name__ == '__main__':
    main()
