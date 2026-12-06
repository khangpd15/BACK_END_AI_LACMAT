"""Install only the evaluated eye detector; preserve existing landmark/classifier weights."""
import argparse,ast,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.learned_eye_roi_runtime_patch import patch_engine,POLICY
from scripts.install_hirschberg_roi_policy import install as copy_staged
RUN=Path('research/hirschberg_localization/runs/learned_eye_roi_eso_exo_20261101_v1')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def apply_runtime_policy(source,dest):
 source,dest=Path(source),Path(dest);run=source/RUN;done=json.loads((run/'training_completion.json').read_text());approval=json.loads((run/'acceptance.json').read_text());assert done['complete'] and approval['accepted'];assert sha(run/'candidate_best.pt')==done['checkpoint_sha256']
 artifact=Path('models')/POLICY/'eye_roi.pt';target=dest/artifact;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(run/'candidate_best.pt',target)
 for name in ['automatic_upload.py','learned_eye_roi.py']:
  code=(source/'research/hirschberg_localization'/name).read_text(encoding='utf-8');code=code.replace('from research.hirschberg_localization.','from app.hirschberg_runtime.research.hirschberg_localization.');ast.parse(code);(dest/'research/hirschberg_localization'/name).write_text(code,encoding='utf-8')
 engine=dest/'scripts/hirschberg_engine.py';engine.write_text(patch_engine(engine.read_text(encoding='utf-8')),encoding='utf-8')
 bundle_path=dest/'model_bundle.json';bundle=json.loads(bundle_path.read_text(encoding='utf-8'));bundle['artifacts']['eye_roi']=dict(path=artifact.as_posix(),sha256=sha(target),bytes=target.stat().st_size,source_relative_path=(RUN/'candidate_best.pt').as_posix());bundle['roi_detector_policy']=POLICY;bundle['roi_detector_supervision']='Weak boxes from prior TRAIN snapshot; patient independence unresolved';bundle_path.write_text(json.dumps(bundle,indent=2)+'\n',encoding='utf-8')
 manifest_path=dest/'manifest.json';manifest=json.loads(manifest_path.read_text(encoding='utf-8'));inventory={i['path']:i for i in manifest['files']}
 for p in [target,engine,bundle_path,dest/'research/hirschberg_localization/automatic_upload.py',dest/'research/hirschberg_localization/learned_eye_roi.py']:
  rel=p.relative_to(dest).as_posix();inventory[rel]=dict(path=rel,sha256=sha(p),bytes=p.stat().st_size)
 manifest.update(files=sorted(inventory.values(),key=lambda r:r['path']),roiDetectorPolicy=POLICY);manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')

def stage(source,backend,out):
 out.mkdir(parents=True,exist_ok=True);rt=Path('app/hirschberg_runtime');relpaths=[rt/'scripts/hirschberg_engine.py',rt/'research/hirschberg_localization/automatic_upload.py',rt/'model_bundle.json',rt/'manifest.json',Path('scripts/update_trained_hirschberg_bundle.py')];before={}
 for rel in relpaths:
  target=out/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(backend/rel,target);before[rel.as_posix()]=sha(backend/rel)
 for rel in [rt/'research/hirschberg_localization/learned_eye_roi.py',rt/'models'/POLICY/'eye_roi.pt',Path('tests/model/test_learned_eye_roi.py')]:before[rel.as_posix()]=sha(backend/rel) if (backend/rel).exists() else None
 apply_runtime_policy(source,out/rt)
 installer=out/'scripts/update_trained_hirschberg_bundle.py';code=installer.read_text(encoding='utf-8');anchor="    inventory = {item['path']: item for item in manifest['files']}"
 if "scripts/install_learned_eye_roi.py" not in code:
  assert code.count(anchor)==1
  code=code.replace(anchor,"    runpy.run_path(str(source / 'scripts/install_learned_eye_roi.py'))['apply_runtime_policy'](source, dest)\n    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))\n"+anchor)
 installer.write_text(code,encoding='utf-8')
 test=out/'tests/model/test_learned_eye_roi.py';test.parent.mkdir(parents=True,exist_ok=True);code=(source/'tests/research/test_learned_eye_roi.py').read_text(encoding='utf-8').replace('from research.hirschberg_localization.','from app.hirschberg_runtime.research.hirschberg_localization.')
 code+='''\n\ndef test_installed_detector_is_loaded_and_hash_verified():
    from app.services.trained_hirschberg_service import load_trained_hirschberg
    engine=load_trained_hirschberg()
    assert engine.roi_detector is not None
    assert engine.model_info['roi_policy']=='learned_eye_roi_eso_exo_v1'
    assert 'eye_roi.pt' in engine.checkpoints
    assert not engine.roi_detector.detect(Image.new('RGB',(800,200),(128,128,128)))[0]
'''
 test.write_text(code,encoding='utf-8')
 for p in out.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
 (out.parent/'deployment_plan.json').write_text(json.dumps(dict(backend=str(backend),preimages=before,files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}),indent=2));print('Staged',len(before),'files including new detector checkpoint.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--backend',type=Path,default=Path('D:/REMICARE-STRABISMUS-AI-HIRSCHBERG'));p.add_argument('--stage',type=Path,default=resolve_workspace_path(ROOT/RUN/'backend_candidate'));p.add_argument('--apply',action='store_true');args=p.parse_args()
 if args.apply:copy_staged(args.stage,args.backend)
 else:stage(ROOT,args.backend,args.stage)
