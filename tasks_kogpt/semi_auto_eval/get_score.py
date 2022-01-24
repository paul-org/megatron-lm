import argparse
import json
from scipy import stats
import numpy as np
from sklearn.metrics import roc_auc_score


def define_argparser():
    p = argparse.ArgumentParser()

    p.add_argument('--hyp_fn', required=True)
    p.add_argument('--ref_fn', required=True)
    # p.add_argument('--output_fn', required=True)

    config = p.parse_args()

    return config


def read_jsonl(fn):
    ret = []
    
    with open(fn, 'r') as f:
        for line in f.readlines():
            if line.strip() != '':
                ret += [json.loads(line.strip())]

    return ret


def get_hyp_score(pos_scores, neg_scores):
    # pos_sum = sum([np.exp(score) for score in pos_scores])
    # neg_sum = sum([np.exp(score) for score in neg_scores])

    # return 1 - (pos_sum / (pos_sum + neg_sum))
    pos_sum = sum([np.exp(-score) for score in pos_scores])
    neg_sum = sum([np.exp(-score) for score in neg_scores])

    return pos_sum / (pos_sum + neg_sum)


def get_result(hyp_data, ref_data):
    result = []
    cat_hyp_scores = {}
    cat_ref_scores = {}

    for hyp, ref in zip(hyp_data, ref_data):
        org_id = hyp['id']
        cat = ref['category']

        n_hyp_scores = len(hyp['losses'])
        assert ref["positive_cnt"] + ref["negative_cnt"] == n_hyp_scores, "%d + %d != %d" % (
            ref["positive_cnt"],
            ref["negative_cnt"],
            n_hyp_scores,
        )

        hyp_score = get_hyp_score(
            pos_scores=hyp['losses'][:ref["positive_cnt"]],
            neg_scores=hyp['losses'][ref["positive_cnt"]:],
        )
        ref_score = ref['avg_score']

        if cat_hyp_scores.get(cat) is not None:
            cat_hyp_scores[cat] += [hyp_score]
            cat_ref_scores[cat] += [ref_score]
        else:
            cat_hyp_scores[cat] = [hyp_score]
            cat_ref_scores[cat] = [ref_score]

        result += [{
            'org_id': org_id,
            'ref_score': ref_score,
            'hyp_score': hyp_score,
            'raw_scores': hyp['losses'],
        }]

    cat_correlation = {}
    for cat in cat_hyp_scores.keys():
        corr, p_val = stats.pearsonr(
            cat_hyp_scores[cat],
            cat_ref_scores[cat],
        )
        accuracy = sum([(1 if int(s[0] + .5) == int(s[1] + .5) else 0) for s in zip(
            cat_hyp_scores[cat],
            cat_ref_scores[cat],
        )]) / len(cat_hyp_scores[cat])
        if sum([int(s + .5) for s in cat_ref_scores[cat]]) / len(cat_ref_scores[cat]) < 1:
            auroc = roc_auc_score(
                [int(s + .5) for s in cat_ref_scores[cat]],
                cat_hyp_scores[cat],
            )
        else:
            auroc = 0.5

        cat_correlation[cat] = {
            "accuracy": np.round(accuracy, 4),
            "correlation": np.round(corr, 4),
            "p-value": np.round(p_val, 4),
            "auroc": np.round(auroc, 4),
        }

    return result, cat_correlation


if __name__ == '__main__':
    config = define_argparser()
    hyp_data = read_jsonl(config.hyp_fn)
    ref_data = read_jsonl(config.ref_fn)
    result, correlation_dict = get_result(hyp_data, ref_data)

    print(json.dumps(correlation_dict, ensure_ascii=False, indent=4))
    # with open(config.output_fn, "w+") as f:
    #     f.write(json.dumps(correlation_dict, ensure_ascii=False) + "\n")
