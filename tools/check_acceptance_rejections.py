"""Adversarial copies of a real report; source artifacts are never modified."""
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.strategy_factory.research_governance import validate_report


def check(path):
    report = json.loads(Path(path).read_text(encoding='utf-8'))
    baseline = validate_report(report, ROOT)
    if baseline['status'] != 'REPORT_CONTRACT_PASS':
        raise ValueError('must begin with a genuinely valid report contract')
    mutations = {
        'invented_profit': lambda r: r['metrics']['evaluation'].update(net_bps=1e9),
        'candidate_swap': lambda r: r.update(candidate_id='OTHER'),
        'missing_gate': lambda r: r['checks'].pop('causality'),
        'fake_mc_pass': lambda r: r['checks'].update(monte_carlo={'status':'PASS'}),
        'corrupt_ledger_hash': lambda r: r['artifacts']['ledger'].update(sha256='0'*64),
        'unbudgeted_trial': lambda r: r['trials'].append(deepcopy(r['trials'][0])),
        'training_headline': lambda r: r.update(training_pnl_included_in_headline=True),
    }
    outcomes = {}
    for name, change in mutations.items():
        altered = deepcopy(report)
        change(altered)
        try:
            validate_report(altered, ROOT)
        except (ValueError, KeyError) as exc:
            outcomes[name] = {'rejected':True, 'reason':str(exc)}
        else:
            raise AssertionError('accepted corrupt report: '+name)
    return dict(baseline=baseline['status'], report=str(path), rejected=len(outcomes), cases=outcomes)


if __name__ == '__main__':
    print(json.dumps(check(sys.argv[1]), indent=2))
