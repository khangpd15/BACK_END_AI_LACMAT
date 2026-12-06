"""Integrity and unchanged inference contract checks for completed pilot."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path
from scripts.hirschberg_paired_pupil_weight_pilot import MODEL,PRIOR,PROTOCOL


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    folder=a.run.resolve();assert folder.is_relative_to(ROOT)
    config=json.loads((folder/'config.json').read_text());done=json.loads((folder/'completion.json').read_text())
    assert done['steps']==280 and sha(PROTOCOL)==config['protocol_sha256']
    assert sha(resolve_workspace_path(ROOT/'scripts/hirschberg_paired_pupil_weight_pilot.py'))==config['source_code_sha256']
    losses=json.loads((folder/'training_losses.json').read_text());assert len(losses)==280 and all(math.isfinite(x) for x in losses)
    protected=json.loads((folder/'protected_before.json').read_text())
    changes=[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h];assert not changes
    import torch
    torch.set_num_threads(4)
    checkpoints={}
    for step in (70,140,210,280):
        path=folder/f'step_{step}.pt';c=torch.load(path,map_location='cpu',weights_only=True)
        assert c['step']==step and c['size']==192 and c['architecture']=='tiny_unet_eye_v3'
        assert c['sampler_indices_sha256']==config['source_index_plan_sha256'] and c['paired_pupil_weight']==2
        assert all(torch.isfinite(t).all() for t in c['state_dict'].values())
        checkpoints[str(step)]=sha(path)
    rows=json.loads((PRIOR/'development_snapshot.json').read_text());row=next(r for r in rows if r['split']=='train')
    smoke={}
    for name,path in [('retained',MODEL),('weighted',folder/'step_280.pt')]:
        command=[sys.executable,str(resolve_workspace_path(ROOT/'scripts/hirschberg_eye_localizer.py')),'infer','--checkpoint',str(path),'--image',str(image_path(row['relative_path'])),
                 '--orientation',row['orientation'],'--bilateral-crop-confirmed','--device','cpu']
        result=subprocess.run(command,capture_output=True,text=True,timeout=60)
        assert result.returncode==0,result.stderr
        output=json.loads(result.stdout);assert output['clinical_class'] is None and output['status'] in ('HUMAN_REVIEW','INCONCLUSIVE')
        assert output['localizer_checkpoint_sha256']==sha(path)
        smoke[name]={'passed':True,'status':output['status'],'clinical_class':output['clinical_class'],'checkpoint_sha256':sha(path)}
        (folder/f'inference_smoke_{name}.json').write_text(json.dumps(output,indent=2))
    assert sha(MODEL)==config['model_sha256']
    verification={'protected_count':len(protected),'protected_changes':changes,'checkpoints_sha256':checkpoints,
                  'finite_loss_steps':len(losses),'inference_smoke':smoke,'model_promoted':False}
    (folder/'verification.json').write_text(json.dumps(verification,indent=2));print(json.dumps(verification,indent=2))


if __name__=='__main__':main()
