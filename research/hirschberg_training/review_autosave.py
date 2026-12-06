"""Loopback-only annotation storage: atomic snapshots, append-only journal, revision checks."""
import copy
import json
import os
import threading
from datetime import datetime,timezone
from pathlib import Path

from scripts.prepare_hirschberg_602020 import valid_point


def atomic_json(path,value):
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,allow_nan=False)
        stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


class RevisionConflict(ValueError):
    pass


class ReviewStore:
    def __init__(self,directory,queue,queue_sha):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.items={r['image_sha256']:r for r in queue['items']}
        self.queue_sha=queue_sha;self.lock=threading.RLock()
        self.path=self.directory/'draft.json';self.journal=self.directory/'edits.jsonl'
        state=self.empty()
        for path in (self.path,self.directory/'draft.previous.json'):
            if path.exists():
                try:
                    candidate=json.loads(path.read_text(encoding='utf-8'))
                    if candidate.get('queue_sha256')!=queue_sha:raise ValueError('Workspace belongs to another annotation queue')
                    self.validate(candidate);state=candidate;break
                except (json.JSONDecodeError,UnicodeError):continue
        if self.journal.exists():
            raw=self.journal.read_bytes();complete=raw[:raw.rfind(b'\n')+1] if raw else b''
            if complete!=raw:
                recovery=self.directory/('interrupted_journal_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.bak')
                recovery.write_bytes(raw)
                with self.journal.open('wb') as stream:stream.write(complete);stream.flush();os.fsync(stream.fileno())
            for line in complete.splitlines():
                event=json.loads(line)
                if event['queue_sha256']!=queue_sha:raise ValueError('Journal queue mismatch')
                if event['revision']<=state['revision']:continue
                if event['revision']!=state['revision']+1:raise ValueError('Missing journal revision')
                state=self.replay(state,event)
        self.validate(state);self.state=state
        if state['revision']:atomic_json(self.path,state)

    def empty(self):
        return {'schema':'localizer_review_draft_v2','queue_sha256':self.queue_sha,'revision':0,
                'reviewer':'','attested':False,'index':0,'target':next(iter(next(iter(self.items.values()))['targets'])),
                'edits':{},'excluded_images':{},'last_op_id':None,'updated_at':None}

    def validate(self,state):
        if not isinstance(state.get('reviewer'),str) or len(state['reviewer'])>200:raise ValueError('Invalid reviewer')
        if not isinstance(state.get('attested'),bool):raise ValueError('Invalid attestation')
        if not isinstance(state.get('index'),int) or not 0<=state['index']<len(self.items):raise ValueError('Invalid image index')
        keys=set(next(iter(self.items.values()))['targets'])
        if state.get('target') not in keys:raise ValueError('Invalid target')
        if not isinstance(state.get('edits'),dict) or not isinstance(state.get('excluded_images'),dict):raise ValueError('Invalid draft')
        for digest,reason in state['excluded_images'].items():
            if digest not in self.items or not isinstance(reason,str) or len(reason)>500:raise ValueError('Invalid exclusion')
        for digest,targets in state['edits'].items():
            if digest not in self.items or not isinstance(targets,dict):raise ValueError('Unknown image')
            row=self.items[digest]
            for key,value in targets.items():
                if key not in keys or not isinstance(value,dict):raise ValueError('Invalid edited target')
                if value.get('visibility') not in ('unknown','visible','occluded','not_visible'):raise ValueError('Invalid visibility')
                if not isinstance(value.get('reviewed'),bool):raise ValueError('Explicit reviewed flag required')
                point=value.get('xy')
                if point is not None and not valid_point(point,row['width'],row['height']):raise ValueError('Invalid source coordinate')
                if value['reviewed']:
                    if value['visibility']=='unknown':raise ValueError('Reviewed targets need explicit visibility')
                    if value['visibility']=='visible' and point is None:raise ValueError('Reviewed visible target needs a point')
                    if value['visibility']!='visible' and point is not None:raise ValueError('Reviewed hidden target may not have a point')

    def replay(self,state,event):
        result=copy.deepcopy(state)
        result.update(event['metadata'])
        for digest,changes in event['edits'].items():
            if changes is None:result['edits'].pop(digest,None);continue
            targetmap=result['edits'].setdefault(digest,{})
            for key,value in changes.items():
                if value is None:targetmap.pop(key,None)
                else:targetmap[key]=value
        result.update(revision=event['revision'],last_op_id=event['op_id'],updated_at=event['timestamp'])
        return result

    def load(self):
        with self.lock:return copy.deepcopy(self.state)

    def save(self,payload,base_revision,op_id):
        with self.lock:
            if not isinstance(op_id,str) or not 1<=len(op_id)<=100:raise ValueError('Operation ID required')
            if op_id==self.state['last_op_id']:return self.load()
            if base_revision!=self.state['revision']:raise RevisionConflict('Draft changed in another session; reload before overwriting')
            fields=('reviewer','attested','index','target','edits','excluded_images')
            draft={**self.state,**{key:payload[key] for key in fields}}
            self.validate(draft)
            metadata={key:copy.deepcopy(draft[key]) for key in fields if key!='edits' and draft[key]!=self.state[key]}
            edits={}
            for digest in set(draft['edits'])|set(self.state['edits']):
                if digest not in draft['edits']:edits[digest]=None;continue
                before=self.state['edits'].get(digest,{});after=draft['edits'][digest]
                changes={k:copy.deepcopy(after.get(k)) for k in set(before)|set(after) if before.get(k)!=after.get(k)}
                if changes:edits[digest]=changes
            event={'revision':self.state['revision']+1,'queue_sha256':self.queue_sha,'op_id':op_id,
                   'timestamp':datetime.now(timezone.utc).isoformat(),'metadata':metadata,'edits':edits}
            updated=self.replay(self.state,event)
            # A successful response is sent only after journal and snapshot have reached disk.
            with self.journal.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
            if self.state['revision']:atomic_json(self.directory/'draft.previous.json',self.state)
            self.state=updated
            atomic_json(self.path,self.state)
            return self.load()

    def export(self):
        with self.lock:
            state=self.state
            if not state['reviewer'].strip() or not state['attested']:raise ValueError('Reviewer and human attestation required')
            records=[]
            for digest,targets in state['edits'].items():
                if digest in state['excluded_images']:continue
                confirmed={k:copy.deepcopy(v) for k,v in targets.items() if v['reviewed']}
                if not confirmed:continue
                row=self.items[digest]
                records.append({'image_sha256':digest,'subject_id':row['subject_id'],
                                'coordinate_space':'stored_source_pixels','targets':confirmed})
            if not records:raise ValueError('No explicitly reviewed targets to export')
            document={'schema':'localizer_train_review_v1','human_review_attested':True,'reviewer':state['reviewer'].strip(),
                      'timestamp':datetime.now(timezone.utc).isoformat(),'records':records,
                      'selection_policy':'reviewed_images_only','excluded_images':copy.deepcopy(state['excluded_images']),
                      'queue_sha256':self.queue_sha,'draft_revision':state['revision']}
            path=self.directory/'localizer_train_human_reviews.json';atomic_json(path,document)
            return document
