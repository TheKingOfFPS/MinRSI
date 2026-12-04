"""CPU analysis of aligned trajectory identities. All rates are fractions."""
from collections import Counter, defaultdict
from statistics import mean, stdev
from fences import classify
from stage1_metrics import bounds, prefix_pass
from stability import event_state


def reward(row):
    v=row.get("score",{}).get("reward",row.get("reward"))
    if v not in (0,1,-1,None):
        raise ValueError("Invalid reward")
    return None if v in (-1,None) else v


def key(r):
    return (r["question_id"],r["draw"])


def index(rows):
    out={}
    for r in rows:
        k=key(r)
        if k in out: raise ValueError("Repeated question and draw")
        out[k]=r
    return out


def model_text(r):
    if r.get("observation_tokens",0) or r.get("tool_calls"):
        return r["scoring_generation"]
    return r.get("generation",r.get("scoring_generation",""))


def strategy(rows):
    n=python=legacy=strict=0
    groups={False:[],True:[]}
    for r in rows:
        f,h,s=classify(model_text(r))
        n+=1; python+=f; legacy+=h; strict+=s; groups[f].append(reward(r))
    acc={str(k):bounds(v) for k,v in groups.items()}
    return dict(n=n,python=python,python_rate=python/n if n else None,code_output_header=legacy,
                simulated_complete=strict,simulated_complete_rate=strict/n if n else None,
                accuracy=bounds(groups[True]+groups[False]),conditional_accuracy=acc)


def paths(before,middle,after):
    if not before.keys()==middle.keys()==after.keys():raise ValueError("Different fixed item / draw universes")
    result={f"{i:03b}":[[],[],[]] for i in range(8)}
    for k in before:
        rows=before[k],middle[k],after[k]
        g="".join(str(int(classify(model_text(r))[0])) for r in rows)
        for i,r in enumerate(rows):result[g][i].append(reward(r))
    return {g:dict(n=len(x[0]),r0=bounds(x[0]),r5=bounds(x[1]),r15=bounds(x[2]),
               r0_r5=transitions(x[0],x[1]),r5_r15=transitions(x[1],x[2])) for g,x in result.items()}


def transitions(xs,ys):
    c=Counter((a,b) for a,b in zip(xs,ys,strict=True))
    return dict(wrong_to_right=c[0,1],right_to_wrong=c[1,0],both_right=c[1,1],both_wrong=c[0,0],
                unresolved=sum(v for pair,v in c.items() if None in pair))


def tools(rows):
    c=Counter()
    for r in rows:
        c["responses"]+=1; events=r.get("tool_calls",[])
        c["called"]+=bool(events);c["multiple"]+=len(events)>1;c["calls"]+=len(events)
        c["infrastructure_faults"]+=bool(r.get("infra_fault"))
        pending=False; repaired=False
        for e in events:
            status=e.get("status","unknown")
            if not e.get("code_executed"): continue
            c["executed"]+=1;c["status_"+status]+=1
            if status=="error" and e.get("obs_tokens",0)>0:
                pending=True
            elif pending and status=="ok":
                repaired=True
        c["visible_error_trajectories"]+=pending;c["later_execution_success"]+=repaired
        c["later_execution_success_final_correct"]+=bool(repaired and reward(r)==1)
        c["model_tokens"]+=r.get("action_tokens",len(r.get("token_ids",[])))
        c["observation_tokens"]+=r.get("observation_tokens",0)
        c["length_terminated"]+=r.get("finish_reason")=="length"
    return dict(c)


def stability(a,b,golds):
    if a.keys()!=b.keys():raise ValueError("Different stability cohorts")
    results={}
    cohorts={"all":[],"both_called":[],"both_visible_error":[],"both_correct_scalar":[],"both_literal":[]}
    for k in a:
        x,y=(event_state(row,golds[k[0]]) for row in (a[k],b[k]))
        for name,keep in [("all",True),("both_called",x["called"] and y["called"]),
                          ("both_visible_error",x["errors"] and y["errors"]),("both_correct_scalar",x["scalar"] and y["scalar"]),
                          ("both_literal",x["literal"] and y["literal"])]:
            if keep:cohorts[name].append((x,y))
    for name,pairs in cohorts.items():
        label={"both_correct_scalar":"post","both_literal":"literal_correct"}.get(name,"score")
        results[name]={"n":len(pairs),"metric":label,"before":bounds([x[label] for x,_ in pairs]),
            "after":bounds([y[label] for _,y in pairs]),"changes":transitions([x[label] for x,_ in pairs],[y[label] for _,y in pairs])}
        if name=="both_visible_error":
            for i,k in enumerate(("before","after")):
                results[name][k+"_changed_code_succeeded"]=sum(p[i]["changed"] for p in pairs)
    return results


def by_seed(values):
    return dict(n=len(values),mean=mean(values) if values else None,sd=stdev(values) if len(values)>1 else None,
                min=min(values,default=None),max=max(values,default=None))


def prefix_metrics(draws, expected):
    if any(set(d)!=set(range(expected)) for d in draws.values()):raise ValueError("Incomplete draws")
    groups=[list(d[k] for k in range(expected)) for d in draws.values()]
    result={"Greedy" if expected==1 else f"Avg@{expected}":bounds([v for g in groups for v in g])}
    if expected>1:
        for k in (1,8,32):
            if k<=expected:result[f"Pass@{k}"]=bounds([prefix_pass(g,k) for g in groups])
    return result
