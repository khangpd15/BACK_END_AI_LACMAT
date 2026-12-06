"""Finish artifact metadata after a sandbox denied the top-level hard link."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.prepare_hirschberg_602020 import sha
out=ROOT/'research/hirschberg_training/runs/resnet50_hpo_validation_20261122_v1'
if (out/'completion.json').exists(): raise ValueError('Already finalized; refusing to overwrite')
read=lambda n:json.loads((out/n).read_text(encoding='utf-8'))
write=lambda n,v:(out/n).write_text(json.dumps(v,indent=2),encoding='utf-8')
selection=read('selected_config.json');seeds=read('seed_comparison.json')['seeds'];chosen=next(r for r in seeds if r['seed']==42)
assert sha(out/'classifier_best.pt')==chosen['sha256']
before=read('integrity_before.json')
for rel,h in before.items():assert sha(ROOT/rel)==h,rel
base=ROOT/'research/hirschberg_training/runs/shared_602020_20261122_v1';old=json.loads((base/'bundle.json').read_text())
write('bundle.json',{'classifier':{'path':'classifier_best.pt','sha256':chosen['sha256'],'config':selection['config'],'seed':42},'localizer':{'path':(base/old['localizer']['path']).relative_to(ROOT).as_posix(),'sha256':old['localizer']['sha256']},'runtime_promoted':False,'calibrated':False})
results=read('search_results.json')+read('confirmation_results.json');assert len(results)==33
write('training_history.json',{r['id']+'_seed'+str(r['seed']):json.loads((out/r['checkpoint']).parent.joinpath('history.json').read_text()) for r in results})
write('integrity_after.json',{rel:sha(ROOT/rel) for rel in before})
write('completion.json',{'complete':True,'trials':33,'seconds':(out/'seed_comparison.json').stat().st_mtime-(out/'experiment_plan.json').stat().st_mtime,'timing_basis':'wall elapsed plan-to-final train/validation evaluation file timestamp; excludes link-recovery/reporting','trial_training_seconds_sum':sum(r['seconds'] for r in results),'current_test_evaluated':False,'old_classifier_checkpoints_deserialized':False,'protected_hashes_verified':len(before),'gpu_peak_allocated_bytes':max(r['gpu_peak_allocated_bytes'] for r in results),'gpu_peak_reserved_bytes':max(r['gpu_peak_reserved_bytes'] for r in results),'selected':selection['config'],'runtime_promoted':False,'artifact_link_recovery':'hard link created after sandbox denied os.link; no retraining or model changes'})
print(json.dumps({'selected':selection['config'],'seed_metrics':read('seed_comparison.json')['aggregate']['val']},indent=2))
