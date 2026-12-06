"""Review the frozen nine missing Pedseye TRAIN scales in a separate log."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha
from scripts import hirschberg_iris_scale_tool as tool

BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/reference_sources_12fullface_pedseye_v1')
SPEC=BASE/'pedseye_iris_batch_spec.json'
QUEUE=BASE/'pedseye_missing_iris_train_only.jsonl'
REVIEWS=resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_split_verified_v1.jsonl')
LOG=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_pedseye_missing9_v1.jsonl')


def select_train_queue(rows,queue):
    if len(queue)!=9 or len({q['relative_path'] for q in queue})!=9:
        raise ValueError('Expected nine unique queued images')
    if any(q['verified_split']!='train' or not q['relative_path'].startswith('dataset_by_pedseye_manifest/') for q in queue):
        raise ValueError('Only Pedseye train images permitted')
    by_path={r['relative_path']:r for r in rows};selected=[]
    for q in queue:
        row=by_path.get(q['relative_path'])
        if row is None:continue  # Already reviewed images are removed by the shared UI.
        if row['split']!='train' or row['image_sha256']!=q['sha256'] or row['subject_id']!=q['subject_id']:
            raise ValueError('Frozen queue metadata mismatch')
        selected.append(row)
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true');parser.add_argument('--smoke-ui',action='store_true')
    args=parser.parse_args();spec=json.loads(SPEC.read_text())
    for path,digest in spec['protected_inputs'].items():
        if sha(resolve_workspace_path(ROOT/path))!=digest:parser.error('Frozen input changed: '+path)
    queue=[json.loads(l) for l in QUEUE.read_text().splitlines()]
    if args.check:
        rows,gate=tool.readiness(REVIEWS)
        if not gate['ready']:parser.error(json.dumps(gate))
        batch=select_train_queue(rows,queue);reviewed=tool.latest(LOG)
        pending=[r for r in batch if r['relative_path'] not in reviewed]
        print(json.dumps({'cohort':len(batch),'pending':len(pending),'train':len(pending),'val':0,'test':0,'centers_read_only':True,'separate_log':str(LOG)}));return
    previous_selector,previous_argv=tool.select_batch,sys.argv
    try:
        tool.select_batch=lambda rows,limit:select_train_queue(rows,queue)
        sys.argv=[str(Path(tool.__file__)),'--reviews',str(REVIEWS),'--log',str(LOG),'--limit','0']
        if args.smoke_ui:sys.argv.append('--smoke-ui')
        tool.main()
    finally:tool.select_batch,sys.argv=previous_selector,previous_argv


if __name__=='__main__':main()
