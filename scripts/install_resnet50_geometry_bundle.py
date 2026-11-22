"""Export the selected ResNet50/joint48 pair without patient metadata or datasets."""
import argparse
import hashlib
import io
import json
from pathlib import Path

MODEL_ID = 'resnet50_joint48_20261122_v1'
SOURCES = {
    'classifier': ('research/hirschberg_training/runs/resnet50_regularization_20261122_v1/classifier_best.pt',
                   'a5f6b295b1704b800812002a987e2224929d2bd13b0c95b4e4da9d10c5eef1bc'),
    'joint_localizer': ('research/hirschberg_training/runs/shared_602020_20261122_v1/localizer_best.pt',
                        '95c0b91cdfc4f963285c851a18d7608ab27e959f87605ecc1652dda185d1a558'),
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def export_checkpoint(torch, path, value):
    stream = io.BytesIO()
    torch.save(value, stream)
    encoded = stream.getvalue()
    if len(encoded) >= 100 * 1024 * 1024:
        raise RuntimeError('Checkpoint exceeds GitHub per-file limit')
    path.parent.mkdir(parents=True, exist_ok=True)
    # Versioned weights are immutable; rerunning an identical export is allowed.
    if path.exists():
        if path.read_bytes() != encoded:
            raise RuntimeError('Refusing to overwrite a different versioned checkpoint')
    else:
        with path.open('xb') as stream:
            stream.write(encoded)
    restored = torch.load(path, map_location='cpu', weights_only=True)
    assert all(torch.equal(t, restored['state_dict'][k]) for k, t in value['state_dict'].items())


def install(source, dest):
    import torch
    source, dest = source.resolve(), dest.resolve()
    bundle = json.loads((dest / 'model_bundle.json').read_text(encoding='utf-8'))
    checkpoints = {}
    for role, (relative, expected) in SOURCES.items():
        path = source / relative
        if sha(path) != expected:
            raise RuntimeError('Selected source checkpoint changed: ' + role)
        checkpoints[role] = torch.load(path, map_location='cpu', weights_only=True)
    classifier, localizer = checkpoints['classifier'], checkpoints['joint_localizer']
    if classifier['localizer_sha256'] != SOURCES['joint_localizer'][1]:
        raise RuntimeError('Selected classifier does not match selected localizer')
    # Allowlists deliberately exclude subject IDs, image hashes, paths and predictions.
    local_export = {k: localizer[k] for k in ('architecture','state_dict','size','epoch','target_order','seed','split_sha256')}
    local_export['source_checkpoint_sha256'] = SOURCES['joint_localizer'][1]
    local_path = dest / 'models' / MODEL_ID / 'joint_localizer.pt'
    export_checkpoint(torch, local_path, local_export)
    classifier_export = {k: classifier[k] for k in ('architecture','state_dict','seed','epoch','size',
        'geometry_mean','geometry_std','class_order','pretrained_sha256','split_sha256','input_normalization')}
    config_keys = ('id','fine_tuning','batchnorm','backbone_lr','head_lr','weight_decay','batch_size',
                   'dropout','label_smoothing','study_kind','changed_factor')
    classifier_export['config'] = {k:classifier['config'][k] for k in config_keys if k in classifier['config']}
    classifier_export['config']['feature_method'] = 'joint48_v1'
    classifier_export['localizer_sha256'] = sha(local_path)
    classifier_export['source_localizer_sha256'] = SOURCES['joint_localizer'][1]
    classifier_export['source_checkpoint_sha256'] = SOURCES['classifier'][1]
    class_path = dest / 'models' / MODEL_ID / 'classifier.pt'
    export_checkpoint(torch, class_path, classifier_export)
    artifacts = dict(bundle['artifacts'])
    for role, path in (('classifier',class_path),('joint_localizer',local_path)):
        artifacts[role] = {'path':path.relative_to(dest).as_posix(),'sha256':sha(path),
                           'bytes':path.stat().st_size,'source_checkpoint_sha256':SOURCES[role][1]}
    bundle.update(model_id=MODEL_ID, schema_version=2, feature_contract='joint48_v1',
        artifacts=artifacts, research_only=True, independent_validation=False,
        classifier_geometry_source='predicted_joint_localizer_48', classifier_uses_boundary_pupil=False,
        boundary_pupil_usage='measurement and unchanged input/quality/capture guards',
        deployment_decision='explicit_owner_request_after_development_comparison',
        training_split={'train':94,'validation':31,'test':31,'test_used_for_selection':False})
    write_json(dest / 'model_bundle.json', bundle)
    manifest_path = dest / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    inventory = {item['path']:item for item in manifest['files']}
    for path in [dest/'model_bundle.json', class_path, local_path, *dest.rglob('*.py')]:
        relative = path.relative_to(dest).as_posix()
        inventory[relative] = {'path':relative,'sha256':sha(path),'bytes':path.stat().st_size}
    manifest.update(modelId=MODEL_ID, featureContract='joint48_v1', independentValidation=False,
        integrationScope='Selected ResNet50/joint48 matched pair; legacy pupil/ROI/QC retained; no patient metadata',
        files=sorted(inventory.values(),key=lambda item:item['path']))
    write_json(manifest_path,manifest)
    assert all(sha(source/relative)==expected for relative,expected in SOURCES.values())
    print(json.dumps({'model_id':MODEL_ID,'artifacts':{role:artifacts[role] for role in SOURCES}},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--dest',type=Path,default=Path(__file__).resolve().parents[1]/'app/hirschberg_runtime')
    args=parser.parse_args()
    install(args.source,args.dest)
