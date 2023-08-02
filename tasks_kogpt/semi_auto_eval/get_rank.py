import argparse
import json
from numpy import require

import torch


def define_argparser():
    p = argparse.ArgumentParser()

    p.add_argument("--hyp_fn", required=True)
    p.add_argument("--ref_fn", required=True)
    p.add_argument("--fu_fn", required=True)
    p.add_argument("--category", required=True)
    p.add_argument('--output_fn', required=True)

    p.add_argument("--top_k", default=1000, type=int)

    config = p.parse_args()

    return config


def read_jsonl(fn):
    ret = []

    with open(fn, 'r') as f:
        for line in f.readlines():
            if line.strip() != '':
                ret += [json.loads(line.strip())]

    return ret


def read_json(fn):
    with open(fn, "r") as f:
        js = json.load(f)

    return js


def get_rank(hyp_data, ref_data, fu_data):
    n_sessions = len(ref_data)
    n_fus = len(hyp_data[0]["losses"])
    n_pos_fus = ref_data[0]["positive_cnt"]

    # assert n_fus // 2 == n_pos_fus

    ref_score_vector = torch.FloatTensor([ref["avg_score"] for ref in ref_data])
    hyp_score_matrix = torch.FloatTensor(n_sessions, n_fus)
    for session_idx, hyp in enumerate(hyp_data):
        for fu_idx, loss in enumerate(hyp["losses"]):
            hyp_score_matrix[session_idx][fu_idx] = -loss

    # |ref_score_vector| = (n_sessions, )
    # |hyp_score_matrix| = (n_sessions, n_fus)

    ref_labels = (ref_score_vector >= 1.)
    pos_label_cnt = sum(ref_labels)
    neg_label_cnt = len(ref_labels) - pos_label_cnt

    ref_labels = ref_labels.unsqueeze(-1).expand(-1, n_fus)
    pos_likelihoods = hyp_score_matrix.masked_fill(ref_labels, 0).sum(dim=0) / pos_label_cnt
    neg_likelihoods = hyp_score_matrix.masked_fill(~ref_labels, 0).sum(dim=0) / neg_label_cnt

    pos_likelihoods = pos_likelihoods[:n_pos_fus]
    neg_likelihoods = neg_likelihoods[n_pos_fus:]

    print(float(ref_score_vector.mean()))
    ref_score_vector = ref_score_vector - ref_score_vector.mean()
    hyp_score_matrix = hyp_score_matrix - hyp_score_matrix.median()

    scores = torch.matmul(ref_score_vector.reshape(1, -1), hyp_score_matrix).squeeze()
    pos_fu_scores = scores[:n_pos_fus]
    neg_fu_scores = scores[n_pos_fus:]

    # assert len(pos_fu_scores) == len(neg_fu_scores)

    pos_sorted, pos_indice = torch.sort(pos_fu_scores, descending=True)
    neg_sorted, neg_indice = torch.sort(neg_fu_scores)

    pos_top_k = []
    for score, idx in zip(pos_sorted, pos_indice):
        pos_top_k += [[fu_data["positive"][idx], float(score), float(pos_likelihoods[idx])]]
        if len(pos_top_k) >= config.top_k:
            break

    neg_top_k = []
    for score, idx in zip(neg_sorted, neg_indice):
        neg_top_k += [[fu_data["negative"][idx], float(score), float(neg_likelihoods[idx])]]
        if len(neg_top_k) >= config.top_k:
            break

    # pos_sorted, pos_indice = torch.sort(pos_likelihoods, descending=True)
    # neg_sorted, neg_indice = torch.sort(neg_likelihoods, descending=True)

    # pos_top_k = []
    # for likelihood, idx in zip(pos_sorted, pos_indice):
    #     pos_top_k += [[fu_data["positive"][idx], float(pos_fu_scores[idx]), float(likelihood)]]
    #     if len(pos_top_k) >= config.top_k:
    #         break

    # neg_top_k = []
    # for likelihood, idx in zip(neg_sorted, neg_indice):
    #     neg_top_k += [[fu_data["negative"][idx], float(neg_fu_scores[idx]), float(likelihood)]]
    #     if len(neg_top_k) >= config.top_k:
    #         break

    return pos_top_k, neg_top_k


def append_output(fn, category, pos_top_k, neg_top_k):
    pos_top_k_fus, pos_top_k_scores, pos_likelihoods = zip(*pos_top_k)
    neg_top_k_fus, neg_top_k_scores, neg_likelihoods = zip(*neg_top_k)
    ret = {
        "positive": list(zip(list(pos_top_k_fus), pos_top_k_scores, pos_likelihoods))[:5],
        "negative": list(zip(list(neg_top_k_fus), neg_top_k_scores, neg_likelihoods))[:5],
    }
    print(category)
    print(json.dumps(ret, indent=4, ensure_ascii=False))

    try:
        with open(fn, "r") as f:
            js = json.load(f)
    except FileNotFoundError:
        js = {}

    js[category] = {
        "positive": list(pos_top_k_fus),
        "negative": list(neg_top_k_fus),
        "pos_scores": pos_top_k_scores,
        "neg_scores": neg_top_k_scores,
        "pos_likelihoods": pos_likelihoods,
        "neg_likelihoods": neg_likelihoods,
    }

    with open(fn, "w", encoding="utf-8") as f:
        f.write(json.dumps(js, indent=4, ensure_ascii=False))


if __name__ == '__main__':
    config = define_argparser()
    hyp_data = read_jsonl(config.hyp_fn)
    ref_data = read_jsonl(config.ref_fn)
    fu_data = read_json(config.fu_fn)[config.category]

    pos_top_k, neg_top_k = get_rank(hyp_data, ref_data, fu_data)
    append_output(config.output_fn, config.category, pos_top_k, neg_top_k)
