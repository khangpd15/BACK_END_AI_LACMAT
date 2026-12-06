"""Stage/install the evaluated ROI and feedback policy without changing weights."""
import argparse,ast,hashlib,json,runpy,shutil
from pathlib import Path
POLICY='bilateral_cascade_consensus_v1'
MODULES=('automatic_upload.py','bilateral_roi.py','boundary_pupil.py','screening_feedback.py')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def patch_engine(code):
 if 'from app.hirschberg_runtime.research.hirschberg_localization.screening_feedback import screening_feedback' not in code:
  code="from app.hirschberg_runtime.research.hirschberg_localization.screening_feedback import screening_feedback\n"+code
 if "self.model_info['roi_policy']" not in code:
  code=code.replace('        self.frozen_rois = {}',"        self.model_info['roi_policy'] = '"+POLICY+"'\n        self.frozen_rois = {}")
 old="record['roi_source'] = 'paired_eye_cascade_plus10percent_padding' if kind == 'bilateral_detected' else 'online_detector_CNN_ROI_plus10percent_padding'"
 new="record['roi_source'] = record.get('eye_roi_fallback', {}).get('method', 'paired_eye_cascade') + '+10percent_padding' if kind == 'bilateral_detected' else 'online_detector_CNN_ROI_plus10percent_padding'"
 code=code.replace(old,new)
 if "record['reason_vi_diagnostic']" not in code:
  assert code.count('        return record')==1
  code=code.replace('        return record',"        record['feedback'] = screening_feedback(record['screening'])\n        record['reason_vi_diagnostic'] = record['reason_vi']\n        if record['screening']['status'] == 'INCONCLUSIVE':\n            record['reason_vi'] = record['feedback']['message']\n        return record")
 ast.parse(code);return code

def patch_service(code):
 tree=ast.parse(code);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='screening_message');lines=code.splitlines(keepends=True)
 replacement="def screening_message(screening):\n    from app.hirschberg_runtime.research.hirschberg_localization.screening_feedback import screening_feedback\n    return screening_feedback(screening)['message']\n"
 code=''.join(lines[:fn.lineno-1])+replacement+''.join(lines[fn.end_lineno:])
 if "'failureCategory':" not in code:
  code=code.replace("    screening = record['screening']", "    screening = record['screening']\n    feedback = record['feedback']")
  code=code.replace("'reason': screening.get('reason'), 'message': screening_message(screening),", "'reason': screening.get('reason'), 'message': feedback['message'],\n        'failureCategory': feedback['category'], 'nextAction': feedback['next_action'], 'feedback': feedback,")
 ast.parse(code);return code

def apply_runtime_policy(source,dest):
 """Called by the bundle installer AFTER its frozen engine copy, BEFORE hashing."""
 source,dest=Path(source),Path(dest);folder=dest/'research/hirschberg_localization';folder.mkdir(parents=True,exist_ok=True)
 for name in MODULES:
  code=(source/'research/hirschberg_localization'/name).read_text(encoding='utf-8')
  code=code.replace('from research.hirschberg_localization.', 'from app.hirschberg_runtime.research.hirschberg_localization.')
  ast.parse(code);(folder/name).write_text(code,encoding='utf-8')
 engine=dest/'scripts/hirschberg_engine.py';engine.write_text(patch_engine(engine.read_text(encoding='utf-8')),encoding='utf-8')
 bundle=dest/'model_bundle.json';b=json.loads(bundle.read_text(encoding='utf-8'));b['roi_detector_policy']=POLICY;bundle.write_text(json.dumps(b,indent=2)+'\n',encoding='utf-8')
 service=dest.parent/'services/trained_hirschberg_service.py'
 if service.exists():service.write_text(patch_service(service.read_text(encoding='utf-8')),encoding='utf-8')

def stage(source,backend,out):
 out.mkdir(parents=True,exist_ok=True);before={};runtime=Path('app/hirschberg_runtime')
 paths=[runtime/'scripts/hirschberg_engine.py',runtime/'model_bundle.json',runtime/'manifest.json',Path('app/services/trained_hirschberg_service.py'),Path('scripts/update_trained_hirschberg_bundle.py')]
 for rel in paths:
  p=backend/rel;q=out/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);before[rel.as_posix()]=sha(p)
 for name in MODULES:
  rel=runtime/'research/hirschberg_localization'/name;before[rel.as_posix()]=sha(backend/rel) if (backend/rel).exists() else None
 apply_runtime_policy(source,out/runtime)
 installer=out/'scripts/update_trained_hirschberg_bundle.py';code=installer.read_text(encoding='utf-8')
 if "runpy.run_path(str(source / 'scripts/install_hirschberg_roi_policy.py'))" not in code:
  anchor="    inventory = {item['path']: item for item in manifest['files']}"
  assert code.count(anchor)==1
  code=code.replace(anchor,"    import runpy\n    runpy.run_path(str(source / 'scripts/install_hirschberg_roi_policy.py'))['apply_runtime_policy'](source, dest)\n"+anchor)
 installer.write_text(code,encoding='utf-8')
 test=out/'tests/model/test_roi_policy.py';test.parent.mkdir(parents=True,exist_ok=True)
 code=(source/'tests/research/test_bilateral_roi.py').read_text(encoding='utf-8').replace('from research.hirschberg_localization.', 'from app.hirschberg_runtime.research.hirschberg_localization.')
 code+='''\n\ndef test_api_feedback_has_distinct_localization_and_capture_fields(monkeypatch):
    from app.services import trained_hirschberg_service as service
    from app.hirschberg_runtime.research.hirschberg_localization.screening_feedback import screening_feedback
    class Engine:
        def process(self, *args):
            s = {'status': 'INCONCLUSIVE', 'reason': 'invalid_input_contract', 'input_reasons': ['image_left:missing_or_invalid_roi'], 'classifier_called': False}
            return {'screening': s, 'feedback': screening_feedback(s), 'model': {}, 'eyes': {}, 'orientation': 'unmirrored', 'input_kind': 'auto'}
    monkeypatch.setattr(service, 'load_trained_hirschberg', lambda: Engine())
    result = service.predict_trained_hirschberg(b'input')
    assert result['failureCategory'] == 'localization'
    assert result['nextAction'] == 'review_localization_overlay'
    assert result['screening']['classifier_called'] is False
    assert result['feedback']['capture_issues'] == []
'''
 test.write_text(code,encoding='utf-8');before['tests/model/test_roi_policy.py']=sha(backend/'tests/model/test_roi_policy.py') if (backend/'tests/model/test_roi_policy.py').exists() else None
 manifest_path=out/runtime/'manifest.json';m=json.loads(manifest_path.read_text(encoding='utf-8'));inventory={x['path']:x for x in m['files']}
 for p in (out/runtime).rglob('*'):
  if p.is_file() and p!=manifest_path:
   rel=p.relative_to(out/runtime).as_posix();inventory[rel]=dict(path=rel,sha256=sha(p),bytes=p.stat().st_size)
 m.update(files=sorted(inventory.values(),key=lambda x:x['path']),roiDetectorPolicy=POLICY);manifest_path.write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
 for p in out.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
 (out.parent/'deployment_plan.json').write_text(json.dumps(dict(backend=str(backend),preimages=before,files={str(p.relative_to(out).as_posix()):sha(p) for p in out.rglob('*') if p.is_file()}),indent=2),encoding='utf-8')
 print('Staged',len(before),'files; Python syntax and runtime manifest updated.')

def install(stage_path,backend):
 plan=json.loads((stage_path.parent/'deployment_plan.json').read_text(encoding='utf-8'));assert backend.resolve()==Path(plan['backend']).resolve()
 backup=stage_path.parent/'backend_before';backup.mkdir(exist_ok=True)
 for rel,expected in plan['preimages'].items():
  p=backend/rel;actual=sha(p) if p.exists() else None
  assert actual==expected,'Concurrent change: '+rel
  if p.exists():
   q=backup/rel;q.parent.mkdir(parents=True,exist_ok=True)
   if not q.exists():shutil.copy2(p,q)
 for rel,expected in plan['files'].items():
  source=stage_path/rel;assert sha(source)==expected
  target=backend/rel;assert target.resolve().is_relative_to(backend.resolve())
  target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);assert sha(target)==expected
 print('Installed evaluated ROI policy and diagnostic messages. No weights changed.')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--backend',type=Path,default=Path('D:/REMICARE-STRABISMUS-AI-HIRSCHBERG'));p.add_argument('--stage',type=Path,required=True);p.add_argument('--apply',action='store_true');args=p.parse_args()
 if args.apply:install(args.stage,args.backend)
 else:stage(args.source,args.backend,args.stage)
