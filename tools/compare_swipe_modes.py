#!/usr/bin/env python3
"""Controlled A/B replay: same input, clock, axes and thresholds; estimator differs."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from replay_swipe import main as replay


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--config',type=Path)
    p.add_argument('--assume-fps',type=float)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    summaries={}
    for mode in ('palm20','median5'):
        output=args.output_dir/mode
        cmd=['--input',str(args.input),'--output-dir',str(output),'--motion-mode',mode]
        if args.config:cmd+=['--config',str(args.config)]
        if args.assume_fps is not None:cmd+=['--assume-fps',str(args.assume_fps)]
        replay(cmd)
        summary=json.loads((output/'summary.json').read_text())
        blocked,states=Counter(),Counter()
        for line in (output/'frame_results.jsonl').read_text().splitlines():
            for debug in json.loads(line)['debug'].values():
                states[debug['state']]+=1
                blocked.update(debug['metrics'].get('blocked_by',[]))
        summary['state_hand_frame_counts']=dict(states)
        summary['blocked_condition_hand_frame_counts']=dict(blocked)
        summaries[mode]=summary
    a,b=summaries.values()
    ca,cb=dict(a['config']),dict(b['config'])
    ca.pop('motion_mode');cb.pop('motion_mode')
    assert ca==cb and a['input_sha256']==b['input_sha256']
    key=lambda e:(e['frame_index'],e['hand_id'],e['gesture'])
    ea={key(e) for e in a['events']};eb={key(e) for e in b['events']}
    result={'modes':summaries,'shared_exact_frame_events':sorted(ea&eb),
            'palm20_only_exact_frame_events':sorted(ea-eb),'median5_only_exact_frame_events':sorted(eb-ea),
            'note':'Exact-frame differences may be timing shifts of the same action, not new detections. Condition counts are hand-frames, NOT rejected gesture counts. No ground-truth accuracy or winner inferred.'}
    (args.output_dir/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({mode:s['event_count'] for mode,s in summaries.items()}))


if __name__=='__main__':main()
