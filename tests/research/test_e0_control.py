from collections import Counter
import pytest
from scripts.hirschberg_e0_matched_control import BatchStream


def test_fixed_batches_carry_tail_without_discard():
    stream=BatchStream(11,42)
    values=stream.take(8)+stream.take(8)
    assert len(values)==16 and len(set(values[:11]))==11
    assert stream.seen==16 and stream.passes_started==2
    assert max(Counter(values).values())<=2


def test_sampler_checkpoint_resumes_exact_sequence():
    a=BatchStream(218,42);a.take(8)
    saved=a.state();b=BatchStream(1,0);b.restore(saved)
    assert [a.take(8) for _ in range(50)]==[b.take(8) for _ in range(50)]
    assert saved['cursor']==8


def test_same_update_budget_means_same_number_of_examples():
    for count in (218,268):
        stream=BatchStream(count,42)
        for _ in range(1120):assert len(stream.take(8))==8
        assert stream.seen==8960


def test_invalid_stream_parameters():
    with pytest.raises(ValueError):BatchStream(0,42)
    with pytest.raises(ValueError):BatchStream(2,42).take(0)
