import sys
import json


def read_jsonl(fn):
    ret = []

    with open(fn, 'r') as f:
        for line in f.readlines():
            if line.strip() != "":
                ret += [json.loads(line.strip())]

    return ret


def main(hyps, tests, metas, sep="<unused0>"):
    current_id = None
    current_hyp = None
    current_meta = None
    current_text = None
    current_fus = []

    ret = []

    def get_new_item(
        current_id,
        current_hyp,
        current_meta,
        current_text,
        current_fus,
    ):
        pos_fu_map, neg_fu_map = {}, {}
        for idx, (fu, loss) in enumerate(zip(current_fus, current_hyp["losses"])):
            if idx < current_meta["positive_cnt"]:
                pos_fu_map[fu] = round(loss, 4)
            else:
                neg_fu_map[fu] = round(loss, 4)

        return {
            "id": current_id,
            "category": current_meta["category"],
            "text": current_text,
            "positive": pos_fu_map,
            "negative": neg_fu_map,
        }

    for test_sample in tests:
        text = test_sample["text"]
        followup_utter = text.split(sep)[-1]
        text = text.split(sep)[:-1]

        if current_id is None or str(test_sample["org_id"]) != current_id:
            if current_id is not None:
                ret += [get_new_item(
                    current_id,
                    current_hyp,
                    current_meta,
                    current_text,
                    current_fus,
                )]

            current_id = str(test_sample["org_id"])

            hyp = hyps.pop(0)
            assert str(hyp["id"]) == current_id, "%s vs %s" % (hyp["id"], current_id)
            current_hyp = hyp

            meta = metas.pop(0)
            assert str(meta["org_id"]) == current_id, "%s vs %s" % (meta["org_id"], current_id)
            current_meta = meta

            current_text = text
            current_fus = [followup_utter]
        else:
            assert current_text == text
            current_fus += [followup_utter]

    ret += [get_new_item(
        current_id,
        current_hyp,
        current_meta,
        current_text,
        current_fus,
    )]

    return ret


if __name__ == "__main__":
    hyp_fn = sys.argv[1]
    test_fn = sys.argv[2]
    meta_fn = sys.argv[3]
    output_fn = sys.argv[4]

    hyps = read_jsonl(hyp_fn)
    tests = read_jsonl(test_fn)
    metas = read_jsonl(meta_fn)

    outputs = main(hyps, tests, metas)

    with open(output_fn, "w", encoding="utf-8") as f:
        f.write(json.dumps(outputs, indent=4, ensure_ascii=False))
