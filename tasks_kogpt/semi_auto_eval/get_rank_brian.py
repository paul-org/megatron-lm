import argparse
import json
import os
import numpy as np

from tqdm import tqdm
from collections import OrderedDict
from operator import getitem


cat_idx_map = {
    "coherent": "01",
    "errorsrecovery": "02",
    "consistent": "03",
    "diversity": "04",
    "depth": "05",
    "likable": "06",
    "understand": "07",  # "flexible": "08",
    "informative": "09",
    "inquisitive": "10",
    "overall": "11",
}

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


def define_argparser():
    p = argparse.ArgumentParser()

    p.add_argument("--hyp_files", default='./tasks_kogpt/result/full/semi_auto_eval/dev.predict.fu.brian.jsonl')
    p.add_argument("--fu_files", default='./tasks_kogpt/semi_auto_eval/data/fu_candidates.json')
    p.add_argument("--ref_files", default='./tasks_kogpt/semi_auto_eval/data/meta.dev.jsonl')
    p.add_argument('--output_dir', default='./tasks_kogpt/semi_auto_eval')

    config = p.parse_args()

    return config


def make_fu_utterance_pos_neg(fullow_utterance):

    fu_utter_pos_neg={x: {'negative':[], 'positive':[]} for x in fullow_utterance.keys()}

    for quality in fullow_utterance.keys():
        for pos_neg in ['negative', 'positive']:
            for repect in ['friendly', 'polite']:
                #print(pos_neg, repect)
                if pos_neg == 'negative':
                    fu_utter_pos_neg[quality]['negative'] += fullow_utterance[quality][pos_neg][repect]
                elif pos_neg =='positive':
                    fu_utter_pos_neg[quality]['positive'] += fullow_utterance[quality][pos_neg][repect]
                else:
                    raise 'error'
    return fu_utter_pos_neg


def save_fu_rank(sorted_results, category, ut_rank_dict):
    for idx, info in enumerate(sorted_results):
        try:
            #print(idx, info)
            fu_utter, adjusted_loss = info[0], info[1]
            ut_rank_dict[category][fu_utter]['loss'].append(adjusted_loss)
            ut_rank_dict[category][fu_utter]['rank'].append(idx)
        except KeyError:
            ut_rank_dict[category][fu_utter] = {"rank": [], "loss": []}
            ut_rank_dict[category][fu_utter]['loss'].append(adjusted_loss)
            ut_rank_dict[category][fu_utter]['rank'].append(idx)
    return ut_rank_dict

def get_fu_pos_neg_count(meta):
    fu_pos_neg_counts={k: {'pos':0, 'neg':0} for k in cat_idx_map.keys()}
    for meta_info in meta:
        cate=meta_info['category']
        fu_pos_neg_counts[cate][meta_info['pos_neg']] += 1
    return fu_pos_neg_counts


def update_avg_rank_loss(rank_dict):
    for category, fu_info in rank_dict.items():
        for fu, rank_loss in fu_info.items():
            avg_info= {'avg_rank': np.mean(rank_loss['rank']), 'avg_loss': np.mean(rank_loss['loss'])}  # 'avg_opposite_relative_rank' : np.mean(rank_loss['opposite_fu_relative_rank'])}
            rank_dict[category][fu].update(avg_info)
    return


def opposite_fu_relative_rank(ref, target, update_dict, quality):
    for x in ref:
        ut= x[0]
        try:
            update_dict[quality][ut]['opposite_fu_relative_rank'].append(sorted(target + [x], key=lambda x: x[1]).index(x))
        except KeyError:
            update_dict[quality][ut]['opposite_fu_relative_rank']=[]
            update_dict[quality][ut]['opposite_fu_relative_rank'].append(sorted(target + [x], key=lambda x: x[1]).index(x))
    return update_dict


def get_min_max_info(hyp_data):
    min_max_pool={k: {'loss': []} for k in cat_idx_map.keys()}
    idx_cat_map={v: k for k ,v in cat_idx_map.items()}
    for fu_score in hyp_data:
        category = idx_cat_map[str(fu_score['id'])[-2:]]
        min_max_pool[category]['loss'] += fu_score['losses']

    for cate, loss in min_max_pool.items():
        min_max_pool[cate]['max'] = max(loss['loss'])
        min_max_pool[cate]['min'] = min(loss['loss'])
        del min_max_pool[cate]['loss']
    return   min_max_pool


def min_max_scaler(values, category, min_max_info):
    min_val = min_max_info[category]['min']
    max_val = min_max_info[category]['max']
    return list(map(lambda x:( x - min_val) / (max_val - min_val), values))


def sorting_fus(fu_rankings, rank_standard='avg_loss'):
    final_ranked_fu={k: dict() for k in cat_idx_map.keys()}
    final_ranked_fu_simple={k: dict() for k in cat_idx_map.keys()}

    for quality in final_ranked_fu.keys():
        for pos_neg in ['positive', 'negative']:
            final_ranked_fu[quality][pos_neg]= OrderedDict(sorted(fu_rankings[pos_neg][quality].items(),
            key = lambda x: getitem(x[1], rank_standard)))
            final_ranked_fu_simple[quality][pos_neg]=sorted(fu_rankings[pos_neg][quality], key=lambda x: (fu_rankings[pos_neg][quality][x][rank_standard]))
    return final_ranked_fu, final_ranked_fu_simple


def ordered_fus(hyp_data, ref_data, fu_data):
    min_max_pool= get_min_max_info(hyp_data)
    fu_pos_neg_counts=get_fu_pos_neg_count(ref_data)
    fu_utterance_pos_neg= make_fu_utterance_pos_neg(fu_data)

    sorted_result={"Result": list()}
    fu_pos_rankings={k: dict() for k in cat_idx_map.keys()}
    fu_neg_rankings={k: dict() for k in cat_idx_map.keys()}

    for fu_score, meta_info in tqdm(zip(hyp_data, ref_data), total=(len(hyp_data))):

        category = meta_info['category']
        losses = fu_score['losses']
        scaled_losses = min_max_scaler(losses, category, min_max_pool)

        fu_pos=fu_utterance_pos_neg[category]['positive']
        fu_neg=fu_utterance_pos_neg[category]['negative']
        assert len(losses) == len(fu_neg + fu_pos)

        pos_neg_weight=fu_pos_neg_counts[category][meta_info['pos_neg']]/sum(fu_pos_neg_counts[category].values())
        adjusted_human_eval= (meta_info['avg_score']-0.5) * pos_neg_weight

        sorted_neg_results= sorted([(fu, scaled_loss*adjusted_human_eval, loss, scaled_loss) for fu, scaled_loss, loss in  zip(fu_neg,losses[:len(fu_neg)], scaled_losses[:len(fu_neg)]) ], key=lambda x: x[1])
        sorted_pos_results= sorted([(fu, scaled_loss*adjusted_human_eval, loss, scaled_loss) for fu, scaled_loss, loss in  zip(fu_pos,losses[len(fu_neg):], scaled_losses[len(fu_neg):]) ], key=lambda x: x[1])

        context=fu_score['text'][:-(fu_score['text'][::-1].find("화자1:"[::-1]))]
        fu_pos_top10_loss_avg= sum(map(lambda x: x[1], sorted_pos_results[:10]))/10,
        fu_neg_top10_loss_avg= sum(map(lambda x: x[1], sorted_neg_results[:10]))/10,
        prediction = 'neg' if fu_pos_top10_loss_avg >  fu_neg_top10_loss_avg else 'pos'
        result= {
                        "org_id" : meta_info['org_id'],
                        "new_org_id" : meta_info['new_org_id'],
                        "context": context,
                        "category" : category,
                        "human_avg_score": meta_info['avg_score'],
                        "adjusted_human_avg_score": meta_info['avg_score']-0.5,  # adjusted
                        "human_evaluation_for_session":  meta_info["pos_neg"],
                        "prediction" : prediction,
                        "correct": prediction == meta_info["pos_neg"],
                        "pos_fu_loss_rank": {x[0] : (x[2],x[3]) for x in sorted_pos_results}, #original loss
                        "neg_fu_loss_rank": {x[0] : (x[2],x[3]) for x in sorted_neg_results},
                    }
        sorted_result['Result'].append(result)

        # reformatting based on FU as key
        fu_neg_rankings = save_fu_rank(sorted_neg_results, category, fu_neg_rankings)
        fu_pos_rankings = save_fu_rank(sorted_pos_results, category, fu_pos_rankings)

        # Add opposite FU relative rank & loss
        #fu_neg_rankings = opposite_fu_relative_rank(sorted_neg_results, sorted_pos_results, fu_neg_rankings, category)
        #fu_pos_rankings = opposite_fu_relative_rank(sorted_pos_results, sorted_neg_results, fu_pos_rankings, category)

        update_avg_rank_loss(fu_neg_rankings)
        update_avg_rank_loss(fu_pos_rankings)

        #sorting FU based on adjusted loss
        fu_ranking = {'positive':fu_pos_rankings, 'negative': fu_neg_rankings}
        final_fu_full, final_fu_simple = sorting_fus(fu_ranking, rank_standard='avg_loss') #'avg_rank', 'avg_opposite_relative_rank', 'avg_loss'

    return sorted_result , final_fu_full, final_fu_simple


if __name__ == '__main__':
    config = define_argparser()
    hyp_data = read_jsonl(config.hyp_files)
    ref_data = read_jsonl(config.ref_files)
    fu_data = read_json(config.fu_files)

    sorted_result, final_fu, final_fu_simple = ordered_fus(hyp_data, ref_data, fu_data)
    print('Done!')

    with open(os.path.join(config.output_dir, "sorted_result.json"), "w") as json_file2:
        json.dump(sorted_result, json_file2,indent=4,  ensure_ascii=False)
    with open(os.path.join(config.output_dir,"ordered_fu.json"), "w") as json_file2:
        json.dump(final_fu_simple, json_file2,indent=4,  ensure_ascii=False)
