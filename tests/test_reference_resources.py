from live_trading.core.reference_resources import measure


def test_linux_resource_units_and_missing_are_explicit(tmp_path):
    assert measure(tmp_path)['resource_status']=='UNKNOWN'
    (tmp_path/'self').mkdir()
    (tmp_path/'self/status').write_text('VmRSS: 204800 kB\nVmHWM: 307200 kB\n')
    (tmp_path/'meminfo').write_text('MemAvailable: 102400 kB\nSwapTotal: 204800 kB\nSwapFree: 102400 kB\n')
    result=measure(tmp_path)
    assert result['rss_mib']==200 and result['peak_rss_mib']==300
    assert result['available_memory_mib']==100 and result['swap_used_mib']==100
