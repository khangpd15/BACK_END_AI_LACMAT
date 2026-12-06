"""Post-pilot tests, checkpoint integrity, inference contract and protected hashes."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path
from scripts.hirschberg_label_only_pilot import MODEL,freeze_changes,PRIOR,decision


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);a=parser.parse_args();out=a.run.resolve()
    assert out.is_relative_to(ROOT)
    config=json.loads((out/'config.json').read_text());done=json.loads((out/'completion.json').read_text())
    assert sha(resolve_workspace_path(ROOT/'scripts/hirschberg_label_only_pilot.py'))==config['source_code_sha256']
    for name,h in config['frozen_sha256'].items():assert sha(out/name)==h
    original=json.loads((PRIOR/'development_snapshot.json').read_text());rows=json.loads((out/'final_development_snapshot.json').read_text(encoding='utf-8'))
    changes=freeze_changes(original,rows);assert changes==json.loads((out/'label_changes.json').read_text(encoding='utf-8'))
    assert done['steps']==280 and done['decision']==decision(done['primary_vs_matched192'])
    assert not any(done[k] for k in ('model_promoted','test_used','fullface12_used','bbox_applied'))
    protected=json.loads((out/'protected_before.json').read_text())
    check=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not check()
    import torch
    torch.set_num_threads(4)
    checkpoints={}
    for step in (70,140,210,280):
        path=out/f'step_{step}.pt';c=torch.load(path,map_location='cpu',weights_only=True)
        assert c['architecture']=='tiny_unet_eye_v3' and c['size']==192 and c['step']==step and c['seed']==31415
        assert c['sampler_indices_sha256']==config['source_index_plan_sha256'] and c['snapshot_sha256']==config['frozen_sha256']['final_development_snapshot.json']
        assert all(torch.isfinite(v).all() for v in c['state_dict'].values());checkpoints[str(step)]=sha(path)
    losses=json.loads((out/'training_losses.json').read_text());assert len(losses)==280 and all(math.isfinite(x) for x in losses)
    tests=['tests/research/test_label_only_pilot.py','tests/research/test_localization_error_audit.py','tests/research/test_train_pupil_crop_qc.py','tests/research/test_pupil_adjudication.py']
    tested=subprocess.run([sys.executable,'-m','pytest',*tests,'-q'],cwd=ROOT,capture_output=True,text=True,timeout=60)
    (out/'tests.txt').write_text(tested.stdout+'\n'+tested.stderr,encoding='utf-8');assert tested.returncode==0,tested.stdout+tested.stderr
    row=next(r for r in rows if r['split']=='train');smokes={}
    for name,path in [('retained',MODEL),('label_only',out/'step_280.pt')]:
        command=[sys.executable,str(resolve_workspace_path(ROOT/'scripts/hirschberg_eye_localizer.py')),'infer','--checkpoint',str(path),'--image',str(image_path(row['relative_path'])),
                 '--orientation',row['orientation'],'--bilateral-crop-confirmed','--device','cpu']
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=60);assert result.returncode==0,result.stderr
        value=json.loads(result.stdout);assert value['clinical_class'] is None and value['status'] in ('HUMAN_REVIEW','INCONCLUSIVE')
        assert value['localizer_checkpoint_sha256']==sha(path)
        smokes[name]={'passed':True,'status':value['status'],'clinical_class':None};(out/f'inference_smoke_{name}.json').write_text(json.dumps(value,indent=2))
    assert not check() and sha(MODEL)==config['model_sha256']
    verification={'protected_count':len(protected),'protected_changes':check(),'frozen_sha256':config['frozen_sha256'],
                  'tests_passed':True,'test_output':'tests.txt','inference_smokes':smokes,'checkpoint_sha256':checkpoints,'finite_loss_steps':280}
    (out/'verification.json').write_text(json.dumps(verification,indent=2));done.update(tests_passed=True,inference_smokes_passed=True,protected_changes=check(),verification_sha256=sha(out/'verification.json'))
    (out/'completion.json').write_text(json.dumps(done,indent=2))
    lines=['# Frozen pupil label changes','', '| Eye ID | Pupil old | Pupil new | Visibility old → new |', '|---|---|---|---|']
    for c in changes:lines.append(f'| {c["image"]} / {c["eye"]} | {c["pupil_old"]["xy"]} | {c["pupil_new"]["xy"]} | {c["visibility_old"]} → {c["visibility_new"]} |')
    lines+=['','Jak OD keeps old label by explicit reviewer decision. Reflex/class/split/validation unchanged. Original annotations not overwritten.']
    (out/'LABEL_CHANGES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (out/'REPORT.md').open('a',encoding='utf-8') as f:f.write('\nPost-run verification: tests PASS (tests.txt), two inference smokes PASS, protected SHA256 unchanged. See verification.json and LABEL_CHANGES.md.\n')
    groups=json.loads((out/'train_changed_unchanged.json').read_text())
    def number(value):return 'N/A' if value is None else f'{value:.4f}'
    train_lines=['','## Train-only diagnostics — same final GT for both models','',
                 '| Group / model | Eyes | Pupil paired px | Reflex paired px | Vector px | Vector / iris | Paired centers px | Unpaired centers px |',
                 '|---|---|---|---|---|---|---|---|']
    for group in ('changed','unchanged'):
        for model in ('matched192','label_only'):
            g=groups[model][group];m=g['metrics']
            train_lines.append(f'| {group} / {model} | {g["eyes"]} | {number(m["pupil_error"]["mean"])} | {number(m["reflex_error"]["mean"])} | {number(m["vector_error"]["mean"])} | {number(m["normalized_vector_error"]["mean"])} | {number(g["paired_centers"]["mean"])} | {number(g["unpaired_centers"]["mean"])} |')
    train_lines+=['','Changed eyes individually. Errors below are matched192 → label-only, both using final human GT. N/A means missing GT/scale, never a zero error.',
                  '', '| Changed train eye | Pupil px | Reflex px | Vector px |', '|---|---|---|---|']
    points={m:{(p['image'],p['eye'],p['kind']):p for p in groups[m]['changed']['points']} for m in groups}
    eyes={m:{(e['image'],e['eye']):e for e in groups[m]['changed']['per_eye']} for m in groups}
    for c in changes:
        key=c['image'],c['eye'];values=[]
        for kind in ('pupil','reflex'):
            values.append(' → '.join(number(points[m][(*key,kind)]['error_px']) for m in ('matched192','label_only')))
        vector=' → '.join(number(eyes[m][key]['vector_error']) if key in eyes[m] else 'N/A' for m in ('matched192','label_only'))
        train_lines.append(f'| {key[0]} / {key[1]} | {values[0]} | {values[1]} | {vector} |')
    train_lines+=['','These are training-fit diagnostics, not evidence of generalization. All validation eyes have unchanged labels.']
    with (out/'REPORT.md').open('a',encoding='utf-8') as f:f.write('\n'.join(train_lines)+'\n')
    print(json.dumps(verification,indent=2))


if __name__=='__main__':main()
