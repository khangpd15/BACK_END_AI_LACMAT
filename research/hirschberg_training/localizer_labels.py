"""Versioned TRAIN-only enrichment from traceable human annotations; no pseudo-labels."""
import copy
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from app.workspace_paths import WORKSPACE
from scripts.prepare_hirschberg_602020 import TARGETS, sha, valid_point
from research.hirschberg_training.runner import write

SCALE_LOGS = (
    'data/processed/hirschberg_iris_scale_reviews.jsonl',
    'data/processed/hirschberg_iris_scale_pedseye_missing9_v1.jsonl',
)


def supplement_train(rows, sources, authoritative_review_sha):
    """Only fill missing horizontal endpoints; conflicting or incomplete pairs need review."""
    result=copy.deepcopy(rows)
    lookup={r['image_sha256']:r for r in result}
    proposed=defaultdict(list)
    excluded=Counter()
    conflicts=[]
    for source,records in sources:
        latest={r.get('image_sha256'):r for r in records}
        for digest,review in latest.items():
            row=lookup.get(digest)
            if row is None:
                excluded['not_in_frozen_cohort']+=1;continue
            if row['split']!='train':
                excluded['non_train_record']+=1;continue
            valid_review=(review.get('decision')=='accepted' and review.get('annotator')
                          and review.get('reviews_sha256')==authoritative_review_sha
                          and review.get('scale_method')=='human_horizontal_iris_endpoints'
                          and review.get('coordinate_space')=='stored_source_pixels')
            if not valid_review:
                excluded['unverified_review_provenance']+=1;continue
            for side in ('od','os'):
                pair=[review.get('iris_endpoints',{}).get(side+'_'+k) for k in ('iris_left','iris_right')]
                if (review.get('scale_valid',{}).get(side) is not True
                    or not all(valid_point(p,row['width'],row['height']) for p in pair)
                    or pair[0][0]>=pair[1][0]):
                    excluded['invalid_or_unconfirmed_eye_pair']+=1;continue
                for key,point in zip((side+'_iris_left',side+'_iris_right'),pair):
                    proposed[(digest,key)].append({'xy':point,'source':source,
                                                   'annotator':review['annotator'],
                                                   'timestamp':review.get('timestamp')})
    additions=[]
    for (digest,key),entries in proposed.items():
        row=lookup[digest];old=row['targets'][key]
        if len({tuple(e['xy']) for e in entries})!=1:
            conflicts.append({'image_sha256':digest,'target':key,'reason':'human_sources_disagree','candidates':entries});continue
        candidate=entries[0]
        if old['coordinate_valid']:
            if math.dist(old['xy'],candidate['xy'])>1e-6:
                conflicts.append({'image_sha256':digest,'target':key,'reason':'existing_label_disagrees',
                                  'existing':old['xy'],'candidates':entries})
            continue
        row['targets'][key]={**old,'xy':candidate['xy'],'coordinate_valid':True,
                             'visibility':'unknown','visibility_supervised':False,
                             'label_source':'supplemental_human_horizontal_endpoint',
                             'review_provenance':entries}
        additions.append({'image_sha256':digest,'relative_path':row['relative_path'],'target':key,**candidate})
    assert [r for r in result if r['split']!='train']==[r for r in rows if r['split']!='train']
    return result,{'added_coordinates':len(additions),'additions':additions,
                   'conflicts_not_overwritten':conflicts,'excluded':dict(excluded),
                   'new_visibility_labels':0,'new_top_bottom_labels':0,'pseudo_labels_used':False}


def apply_human_patch(rows,document):
    """Import explicit per-target review; never accept unreviewed predictions or held-out rows."""
    if document.get('schema')!='localizer_train_review_v1' or document.get('human_review_attested') is not True:
        raise ValueError('Explicit human review attestation required')
    reviewer=document.get('reviewer','').strip()
    if not reviewer:raise ValueError('Reviewer required')
    result=copy.deepcopy(rows);lookup={r['image_sha256']:r for r in result};seen=set();changes=[]
    for patch in document.get('records',[]):
        row=lookup.get(patch.get('image_sha256'))
        if row is None or row['split']!='train':raise ValueError('Human patches may affect frozen TRAIN only')
        if patch.get('subject_id')!=row['subject_id'] or patch.get('coordinate_space')!='stored_source_pixels':
            raise ValueError('Review identity/coordinate frame mismatch')
        for key,target in patch.get('targets',{}).items():
            if key not in TARGETS or target.get('reviewed') is not True:raise ValueError('Every supplied target must be explicitly reviewed')
            ident=(row['image_sha256'],key)
            if ident in seen:raise ValueError('Duplicate target review')
            seen.add(ident)
            visibility=target.get('visibility');point=target.get('xy')
            if visibility not in ('visible','occluded','not_visible'):raise ValueError('Select an explicit visibility label')
            if visibility=='visible' and not valid_point(point,row['width'],row['height']):raise ValueError('Visible target needs a valid human coordinate')
            if visibility!='visible' and point is not None:raise ValueError('Hidden targets cannot have invented coordinates')
            old=row['targets'][key]
            row['targets'][key]={'xy':point,'visibility':visibility,'coordinate_valid':visibility=='visible',
                                  'visibility_supervised':True,'label_source':'explicit_human_target_review',
                                  'reviewer':reviewer,'previous_label':old}
            changes.append({'image_sha256':row['image_sha256'],'target':key,'reviewer':reviewer})
    if not changes:raise ValueError('No reviewed targets supplied')
    return result,changes


def label_counts(rows):
    return {'images':len(rows),'coordinates':{key:sum(r['targets'][key]['coordinate_valid'] for r in rows) for key in TARGETS},
            'visibility':dict(Counter(t['visibility'] for r in rows for t in r['targets'].values() if t['visibility_supervised'])),
            'iris_visibility_supervised':sum(t['visibility_supervised'] for r in rows for k,t in r['targets'].items() if 'iris' in k)}


def apply_reviewed_images_only(rows,document):
    """Apply explicit labels and keep only newly reviewed TRAIN images, without changing holdouts."""
    updated,changes=apply_human_patch(rows,document)
    confirmed={r['image_sha256'] for r in document['records'] if r.get('targets')}
    excluded=set(document.get('excluded_images',{}))
    keep=confirmed-excluded
    skipped=[{'image_sha256':r['image_sha256'],'subject_id':r['subject_id'],
              'reason':'owner_explicit_quality_exclusion' if r['image_sha256'] in excluded else 'not_reviewed_owner_quality_policy'}
             for r in rows if r['split']=='train' and r['image_sha256'] not in keep]
    result=[r for r in updated if r['split']!='train' or r['image_sha256'] in keep]
    if not any(r['split']=='train' for r in result):raise ValueError('No reviewed TRAIN images remain')
    return result,{'changes':changes,'excluded_images':skipped,'reviewed_only':True}


def prepare_labels(out,human_patch=None):
    splitdir=WORKSPACE/'data/splits/hirschberg_602020_v1'
    rows=[json.loads(l) for l in (splitdir/'all.jsonl').read_text(encoding='utf-8').splitlines()]
    summary=json.loads((splitdir/'summary.json').read_text())
    expected=summary['source_sha256']['data/processed/hirschberg_localization_split_verified_v1.jsonl']
    sources=[(rel,[json.loads(l) for l in (WORKSPACE/rel).read_text(encoding='utf-8-sig').splitlines() if l.strip()]) for rel in SCALE_LOGS]
    enriched,audit=supplement_train(rows,sources,expected)
    audit['source_sha256']={rel:sha(WORKSPACE/rel) for rel in SCALE_LOGS}
    if human_patch:
        enriched,changes=apply_human_patch(enriched,json.loads(human_patch.read_text(encoding='utf-8-sig')))
        audit['explicit_human_patch']={'path':str(human_patch),'sha256':sha(human_patch),'changes':changes}
    audit['before']=label_counts([r for r in rows if r['split']=='train'])
    audit['after']=label_counts([r for r in enriched if r['split']=='train'])
    out.mkdir(parents=True,exist_ok=False)
    (out/'train_enriched.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in enriched if r['split']=='train'),encoding='utf-8')
    write(out/'label_audit.json',audit)
    return rows,enriched,audit


def review_pack(out,training_rows,predictions):
    """Human annotation workspace contains TRAIN only and never writes original labels."""
    by_path={r['relative_path']:r for r in predictions}
    destination=out/'human_review';(destination/'images').mkdir(parents=True,exist_ok=False)
    items=[]
    for row in training_rows:
        assert row['split']=='train'
        source=WORKSPACE/row['relative_path'];assert sha(source)==row['image_sha256']
        name=row['image_sha256']+source.suffix.lower()
        shutil.copyfile(source,destination/'images'/name)
        needs=[key for key,t in row['targets'].items() if not t['coordinate_valid'] or not t['visibility_supervised']]
        hidden=sum(t['visibility_supervised'] and t['visibility']!='visible' for t in row['targets'].values())
        items.append({'image_sha256':row['image_sha256'],'subject_id':row['subject_id'],
                      'relative_path':row['relative_path'],'image':'images/'+name,'width':row['width'],'height':row['height'],
                      'orientation':row['orientation'],'targets':row['targets'],'needs_review':needs,'hidden_reference_targets':hidden,
                      'ai_proposals':by_path[row['relative_path']]['predicted_source_points']})
    items.sort(key=lambda r:(-r['hidden_reference_targets'],-len(r['needs_review']),r['subject_id']))
    write(destination/'queue.json',{'train_only':True,'items':items,'missing_targets_are_not_invisible':True})
    template=(WORKSPACE/'research/hirschberg_training/localizer_review.html').read_text(encoding='utf-8')
    payload=json.dumps(items,ensure_ascii=False).replace('<','\\u003c')
    (destination/'index.html').write_text(template.replace('__REVIEW_DATA__',payload),encoding='utf-8')
    return {'images':len(items),'split':'train','targets_missing_coordinate':sum(not t['coordinate_valid'] for r in training_rows for t in r['targets'].values()),
            'iris_targets_missing_visibility':sum(not t['visibility_supervised'] for r in training_rows for k,t in r['targets'].items() if 'iris' in k),
            'saved_human_reviews':0,'no_labels_auto_accepted':True}
