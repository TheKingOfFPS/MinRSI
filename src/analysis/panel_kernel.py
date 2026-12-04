from collections import defaultdict
from statistics import mean
import numpy as np
import torch
from rsi_common import require as check
from exact import compute_distribution_stats, forward_exact_metrics

def entropy(model, outputs, ids_by_question):
    arrays, trajectories=defaultdict(list),[]
    per_draw=defaultdict(list)
    gaps=[]
    with torch.inference_mode():
        for index,row in enumerate(outputs,1):
            key=row["question_id"]; p=ids_by_question[key]; c=row["token_ids"]
            if not c:
                trajectories.append(dict(id=row["id"],question_id=key,draw=row["draw"],tokens=0,mean=None))
                continue
            exact,surprisal,_,_=forward_exact_metrics(model,p,c)
            behavior=np.array(row["logprobs"],dtype=np.float32)
            gaps.append(float(np.mean(np.abs(surprisal+behavior))))
            arrays[key].append(exact)
            value=float(exact.mean(dtype=np.float64))
            per_draw[key].append(value)
            trajectories.append(dict(id=row["id"],question_id=key,draw=row["draw"],tokens=len(c),mean=value))
            if index%128==0:
                print(f"EXACT_ENTROPY {index}/{len(outputs)}",flush=True)
    by_family={}
    for key,vectors in arrays.items():
        stats=compute_distribution_stats(np.concatenate(vectors))
        stats["draw_mean"]=mean(per_draw[key])
        stats["usable_draws"]=len(vectors)
        by_family[key]=stats
    values=np.concatenate([a for family in arrays.values() for a in family])
    check(all(np.isfinite(values)) and (values>=0).all(),"invalid exact entropy")
    overall=compute_distribution_stats(values)
    overall["family_equal_mean"]=mean(x["draw_mean"] for x in by_family.values())
    overall["family_equal_token_means"]=mean(x["mean"] for x in by_family.values())
    overall["teacher_behavior_logprob_mae_mean"]=mean(gaps)
    check(overall["teacher_behavior_logprob_mae_mean"]<0.12,"4090 logits differ materially from rollout policy")
    return overall,by_family,trajectories,arrays
