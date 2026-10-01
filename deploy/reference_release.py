"""Governed exact-three release producer. No SSH, activation or model fitting.

Runs the safety regression suite, checks registered immutable inputs, then uses
the existing research-to-bundle boundary. Old catalog/latest pointers stay put.
"""
import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream: json.dump(value,stream,indent=2,allow_nan=False)
    return Path(path)


def roster_gate_status(validation, bundle):
    """Derive release admission from the immutable decision, never a label."""
    from analysis.strategy_factory.research_governance import CHECKS

    snapshot = validation.to_dict()
    payload = bundle.to_dict()
    gates = snapshot.get('gates') or {}
    allowed = (
        snapshot.get('shadow_observation_allowed') is True
        and snapshot.get('validation_status') == 'PASS'
        and payload.get('status') in {'SHADOW_OBSERVATION_ALLOWED', 'SHADOW_RUNNING'}
        and all(isinstance(gates.get(key), dict) and gates[key].get('status') == 'PASS' for key in CHECKS)
    )
    # Observation eligibility is not a separate scientific or wallet-return
    # acceptance. This raw fixed-notional release does not establish either.
    return dict(validation_status=snapshot.get('validation_status'),
                scientific_status='NOT_VALIDATED',
                economic_status='NOT_VALIDATED',
                observation_eligibility='ALLOWED' if allowed else 'BLOCKED')


def build(audit_dir, output):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.research_orchestrator import build_research_run,build_validation_snapshot,build_shadow_bundle,write_run_outputs
    from analysis.pipeline_contracts import ExecutionProfile
    from analysis.strategy_factory.three_reference_strategy_backtrader import IDS,SYMBOLS
    from deploy.deploy import iter_deploy_files
    audit_dir=Path(audit_dir).resolve();output=Path(output).resolve()
    if not audit_dir.is_relative_to(ROOT) or not output.is_relative_to(ROOT): raise ValueError('workspace paths required')
    summary=gov.read(audit_dir/'summary.json')
    if summary['source_drift']: raise ValueError('registered audit source drift')
    reports={c:gov.read(audit_dir/c.lower()/'research_report.json') for c in IDS}
    for report in reports.values():
        gov.validate_report(report)
        if any(report['checks'][k]['status']!='PASS' for k in ('causality','data_coverage','ledger_arithmetic')):
            raise ValueError('missing technical proof; no release')
    output.mkdir(parents=True,exist_ok=False)
    tests={str(p.relative_to(ROOT)) for p in (ROOT/'tests').glob('test_reference*.py')}
    tests.update(['tests/test_backtrader_reference_strategy.py','tests/test_three_reference_validation.py',
                  'tests/test_three_reference_report_assembly.py','tests/test_frozen_model_contract.py',
                  'tests/test_three_reference_adapter.py','tests/test_three_reference_routing.py',
                  'tests/test_runtime_store.py','tests/test_runtime_store_fencing.py','tests/test_delayed_entry_schedule.py',
                  'tests/test_shadow_persistence.py','tests/test_paper_transaction.py'])
    tests=sorted(tests)
    command=[sys.executable,'-m','pytest',*tests,'-q','-p','no:cacheprovider','--junitxml='+str(output/'safety-tests.xml')]
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (output/'safety-tests.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    if result.returncode: raise RuntimeError('safety regressions failed; see immutable release log')
    test_evidence=write(output/'runtime_safety.json',dict(status='PASS',command=command,exit_code=result.returncode,
        log_sha256=digest(output/'safety-tests.log'),junit_sha256=digest(output/'safety-tests.xml'),
        server_six_hour_acceptance='NOT_RUN',scientific_economic_acceptance=False))
    roster=[]; files={p.relative_to(ROOT).as_posix():p for p in iter_deploy_files()}
    for i,candidate in enumerate(IDS):
        # Recheck after tests: a concurrent code edit cannot enter this release.
        report=reports[candidate];gov.validate_report(report)
        registration=gov.read(ROOT/report['registration']['path'])
        plan=registration['plan']
        source=ROOT/'analysis/reports/three_reference_runtime_prepare_20260908_v1'/candidate.lower()
        profile_data=gov.read(source/'execution_profile.json')
        profile=ExecutionProfile(**{f.name:profile_data[f.name] for f in fields(ExecutionProfile) if f.name in profile_data})
        params=gov.read(audit_dir/candidate.lower()/'parameters.json')
        models=sorted(source.glob('*production.json'))+sorted(source.glob('*production.joblib'))
        sources=[source/'recipe.json',*models,test_evidence]
        run,manifest=build_research_run(root=ROOT,candidate_id=candidate,candidate_version=plan['candidate_version'],
            blueprint_path=ROOT/plan['blueprint']['path'],report_paths=sources,
            ledger_paths=[ROOT/report['artifacts']['ledger']['path']],data_snapshot_id=registration['plan_hash'],
            context_snapshot_id=digest(ROOT/'data/reference_launch_tail/feature_seed_20260908_17.json'),
            execution_profile=profile,parameters=params,scope='full',scenario='RAW_REFERENCE_FIXED20_BPS',
            engine='backtrader_reference_event_loop',run_id=output.name+'_'+str(i),strict_blueprint=True,
            protocol_report_path=audit_dir/candidate.lower()/'research_report.json')
        gates=dict(report['checks'],runtime_safety_pass=dict(status='PASS',evidence_sha256=digest(test_evidence)))
        validation=build_validation_snapshot(run,report['metrics'],gates,contract_ok=True,safety_ok=True)
        bundle=build_shadow_bundle(run,validation,execution_profile=profile,symbols=[s+'USDT' for s in SYMBOLS],
            sleeve=candidate,component='reference::'+candidate.lower()+'::h'+str(profile.horizon_bars),
            side='LONG' if i==0 else 'SHORT',timeframe='1h',strategy_parameters=params,
            required_context=['ohlcv','aggtrade_large_flow','oi','funding'],risk_cap=dict(mode='raw_reference_not_wallet',reference_notional_usdt=100))
        outputs=write_run_outputs(ROOT,run,manifest,validation,bundle,update_latest_pointer=False)
        run_dir=Path(outputs['run_dir'])
        for path in run_dir.rglob('*'):
            if path.is_file(): files[path.relative_to(ROOT).as_posix()]=path
        roster.append(dict(candidate_id=candidate,candidate_version=plan['candidate_version'],bundle_hash=bundle.to_dict()['bundle_hash'],
            bundle_path=Path(outputs['bundle']).relative_to(ROOT/'analysis').as_posix(),
            contract_status='PASS',**roster_gate_status(validation,bundle)))
    deployment=write(output/'deployment.json',dict(schema_version='three_reference_deployment_v1',deployment_id=output.name,
        candidates=roster,live_execution_enabled=False,reference_notional_usdt=100,observation_mode='RAW_FIXED_NOTIONAL'))
    deployment_relative='analysis/three_reference_deployment_'+output.name+'.json'
    files[deployment_relative]=deployment
    # This package is signed for shadow only, but installer/activation are
    # distinct. Enabled activation is created only by the explicit start step.
    activation=write(output/'activation.json',dict(schema_version='shadow_activation_v1',enabled=False,live_execution_enabled=False,
        deployment_id=output.name,deployment_manifest_sha256=digest(deployment),bundle_hashes={r['candidate_id']:r['bundle_hash'] for r in roster}))
    files['config/three_reference_activation.json']=activation
    files['reference_seed.json']=ROOT/'data/reference_launch_tail/feature_seed_20260908_17.json'
    for relative in ['deploy/reference_release.py','deploy/reference_install.py','deploy/reference_acceptance_check.py','data/reference_flow_tail.py','data/microstructure.py']:
        path=ROOT/relative
        if not path.is_file(): raise ValueError('required release module missing: '+relative)
        files[relative]=path
    for path in (ROOT/'deploy/systemd').glob('tradebot-reference-*.service'): files[path.relative_to(ROOT).as_posix()]=path
    records=[]
    for target,path in sorted(files.items()):
        if path.is_symlink() or any(part.lower().startswith('.env') or part=='.ssh' for part in Path(target).parts):
            raise ValueError('secret/symlink forbidden in release')
        records.append(dict(path=target,sha256=digest(path),bytes=path.stat().st_size))
    release_manifest=write(output/'release_manifest.json',dict(schema_version='three_reference_release_v1',release_id=output.name,
        deployment_manifest=deployment_relative,activation_path='config/three_reference_activation.json',
        seed_path='reference_seed.json',seed_sha256=digest(files['reference_seed.json']),files=records,
        live_execution_enabled=False,automatic_start=False,runtime_safety=gov.read(test_evidence)))
    archive=output/'release.tar.gz'
    with tarfile.open(archive,'x:gz') as tar:
        for target,path in sorted(files.items()): tar.add(path,arcname=target,recursive=False)
        tar.add(release_manifest,arcname='release_manifest.json',recursive=False)
    print(json.dumps(dict(status='RELEASE_BUILT_NOT_STARTED',archive=str(archive),sha256=digest(archive),
        manifest_sha256=digest(release_manifest),files=len(files),bytes=archive.stat().st_size)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit-dir',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();build(args.audit_dir,args.output)
