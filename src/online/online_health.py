"""Avoid selecting for tool avoidance when the executor itself is unavailable."""
from stage1_zeroshot_tir import common_executor_outage

def check_tool_channel(rows):
    known=common_executor_outage(rows)
    if known:
        raise RuntimeError(f'executor outage {known}')
    asked=[r for r in rows if any(s['event']=='native_tool' for s in r['segments'])]
    if len(asked)>1 and all(r['infra_fault'] and not r['tool_calls'] for r in asked):
        kinds=sorted({r['infra_fault']['status'] for r in asked})
        raise RuntimeError(f'no working executor for {len(asked)} requested trajectories: {kinds}')
