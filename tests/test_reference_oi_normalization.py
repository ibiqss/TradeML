import pandas as pd
import pytest
from deploy.reference_bootstrap import normalize_recent_archive_oi
from live_trading.core.reference_sources import align_reference_sources
from test_reference_sources import inputs


def source_pair():
    index=pd.date_range('2026-08-20',periods=300,freq='5min',tz='UTC')
    archive=pd.DataFrame({'open_interest':range(300)},index=index)
    rest=archive.copy()
    rest.index+=pd.Timedelta(minutes=5)
    return archive,rest


def test_normalization_preserves_original_and_records_exact_proof():
    archive,rest=source_pair()
    saved=archive.copy()
    result,proof=normalize_recent_archive_oi(archive,rest,start=archive.index[0])
    pd.testing.assert_frame_equal(archive,saved)
    pd.testing.assert_frame_equal(result,rest)
    assert proof['overlap_count']==300
    assert proof['max_absolute_difference']==0


@pytest.mark.parametrize('issue',['revision','short','old'])
def test_normalization_never_guesses(issue):
    archive,rest=source_pair()
    start=archive.index[0]
    if issue=='revision': rest.iloc[100,0]+=1
    if issue=='short': rest=rest.iloc[:100]
    if issue=='old': start=pd.Timestamp('2025-01-01T00:00Z')
    with pytest.raises(RuntimeError):
        normalize_recent_archive_oi(archive,rest,start=start)


def test_v2_requires_boundary_and_keeps_funding_at_open():
    bars,flow,oi,funding=inputs()
    end=pd.Timestamp('2026-09-08T03:00Z')
    with pytest.raises(RuntimeError,match='boundary'):
        align_reference_sources(bars,flow,oi,funding,decision_at=end,context_policy='frozen_archive_end_v2')
    oi.loc[end]=dict(open_interest=103.,available_at=end+pd.Timedelta(seconds=5))
    with pytest.raises(RuntimeError,match='boundary'):
        align_reference_sources(bars,flow,oi,funding,decision_at=end,context_policy='frozen_archive_end_v2')
    result=align_reference_sources(bars,flow,oi,funding,decision_at=end,
        ready_at=end+pd.Timedelta(seconds=6),context_policy='frozen_archive_end_v2')
    assert list(result.open_interest)==[101.,102.,103.]
