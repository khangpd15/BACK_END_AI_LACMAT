from collections import Counter
import hashlib
import json
import random
import pytest
from scripts.report_hirschberg_e2_control import verify_source_plan


def independent_plan():
    generator=random.Random(42);reference=[]
    for _ in range(40):
        order=list(range(268));generator.shuffle(order);reference.extend(order)
    original=iter(i for i in reference if i<218)
    added=iter(i for i in reference if i>=218)
    values=[next(added) if position%10==0 else next(original) for position in range(1,8961)]
    digest=hashlib.sha256()
    for start in range(0,len(values),8):digest.update(json.dumps(values[start:start+8]).encode())
    counts=Counter(values)
    protocol={'added_indices':list(range(218,268)),'milestones':[280,560,840,1120],
              'planned_exposures':[counts[i] for i in range(268)],'planned_stream_sha256':digest.hexdigest()}
    exposures={'total':8960,'source_counts':{'original':8064,'added':896},
               'stream_sha256':digest.hexdigest(),'rows':[{'times_seen':counts[i]} for i in range(268)]}
    return protocol,exposures


def test_report_replay_matches_independently_constructed_source_schedule():
    protocol,exposures=independent_plan()
    states=verify_source_plan(protocol,exposures)
    assert states[1120]['source_seen']=={'original':8064,'added':896}
    assert states[280]['seen']==2240


def test_report_rejects_changed_exposure_count():
    protocol,exposures=independent_plan()
    exposures['rows'][0]['times_seen']+=1
    with pytest.raises(AssertionError):verify_source_plan(protocol,exposures)


def test_report_rejects_changed_sequence_hash():
    protocol,exposures=independent_plan();exposures['stream_sha256']='0'*64
    with pytest.raises(AssertionError):verify_source_plan(protocol,exposures)
