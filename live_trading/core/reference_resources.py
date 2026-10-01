"""Read-only Linux resource telemetry; unsupported hosts report unknown."""
from pathlib import Path


def measure(proc=Path('/proc')):
    try:
        status={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in (proc/'self/status').read_text().splitlines() if ':' in line}
        memory={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in (proc/'meminfo').read_text().splitlines() if ':' in line}
        def mib(value):
            amount,unit=value.split()
            if unit!='kB': raise ValueError('unexpected memory unit')
            return int(amount)/1024
        return dict(resource_status='MEASURED',rss_mib=mib(status['VmRSS']),peak_rss_mib=mib(status['VmHWM']),
                    available_memory_mib=mib(memory['MemAvailable']),swap_used_mib=mib(memory['SwapTotal'])-mib(memory['SwapFree']))
    except (OSError,ValueError,KeyError):
        return dict(resource_status='UNKNOWN',rss_mib=None,peak_rss_mib=None,available_memory_mib=None,swap_used_mib=None)
