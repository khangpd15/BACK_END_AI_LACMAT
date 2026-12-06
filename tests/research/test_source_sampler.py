from collections import Counter
import pytest
from scripts.hirschberg_source_sampler import CappedSourceStream
from scripts.hirschberg_e0_matched_control import BatchStream


def test_source_schedule_exact_at_every_position_and_full_batches():
    stream=CappedSourceStream(23,[4,8,9],42)
    values=[]
    for _ in range(20):
        batch=stream.take(8);assert len(batch)==8
        assert sum(i in stream.added for i in batch)<=1
        values.extend(batch)
    assert all((index in stream.added)==(position%10==0) for position,index in enumerate(values,1))
    assert stream.source_seen=={'original':144,'added':16}


def test_checkpoint_restores_queued_indices_and_exact_next_sequence():
    first=CappedSourceStream(268,range(218,268),42)
    for _ in range(100):first.take(8)
    saved=first.state()
    assert saved['pending_added']
    restored=CappedSourceStream(2,[1],0);restored.restore(saved)
    assert [first.take(8) for _ in range(200)]==[restored.take(8) for _ in range(200)]
    assert first.state()==restored.state()


def test_order_inside_each_source_matches_uniform_reference_prefix():
    added={1,4,8}
    capped=CappedSourceStream(11,added,42);sample=capped.take(800)
    reference=BatchStream(11,42);original=[];new=[]
    while len(original)<720 or len(new)<80:
        index=reference.take(1)[0]
        (new if index in added else original).append(index)
    assert [i for i in sample if i not in added]==original[:720]
    assert [i for i in sample if i in added]==new[:80]


def test_real_budget_covers_all_eyes_at_prespecified_dose():
    stream=CappedSourceStream(268,range(218,268),42);counts=Counter()
    for _ in range(1120):counts.update(stream.take(8))
    assert stream.seen==8960 and len(counts)==268
    assert stream.source_seen=={'original':8064,'added':896}
    assert sum(counts[i] for i in range(218,268))==896
    assert {counts[i] for i in range(218)}=={36,37}
    assert {counts[i] for i in range(218,268)}=={17,18}


def test_exhausted_source_refills_without_losing_other_queued_samples():
    stream=CappedSourceStream(3,[0,1],12)
    sample=stream.take(1000)
    assert stream.source_seen=={'original':900,'added':100}
    assert sample.count(2)==900
    assert abs(sample.count(0)-sample.count(1))<=1
    state=stream.state()
    assert state['base']['seen']==stream.seen+len(state['pending_original'])+len(state['pending_added'])


def test_invalid_pools_and_batch_size_rejected():
    for count,indices in ((0,[]),(2,[]),(2,[0,1]),(3,[3]),(3,[-1])):
        with pytest.raises(ValueError):CappedSourceStream(count,indices,42)
    with pytest.raises(ValueError):CappedSourceStream(3,[1],42).take(0)
