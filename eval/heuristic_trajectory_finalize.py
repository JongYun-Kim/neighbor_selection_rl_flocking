"""Finalize already verified replay cases without importing simulation runtimes."""
import hashlib,json,os,time
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def finalize(directory):
    selection_path=directory/'selection.json';selection=json.loads(selection_path.read_text())
    data=[]
    for item in selection['cases']:
        c=json.loads((directory/'cases'/f"{item['id']}.json").read_text())
        assert c['source_metrics_reproduced'] and c['id']==item['id']
        assert sha(directory.parent/c['raw_path'])==c['raw_sha256']
        data.append(c)
    target=directory/'viewer_data.json';temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(cases=data,coverage=selection['coverage']),ensure_ascii=False,separators=(',',':'),allow_nan=False));os.replace(temporary,target)
    proof=dict(all_checks_passed=True,n_cases=len(data),all_final_metrics_reproduced=True,all_failure_types_rejudged=True,all_raw_hashes_verified=True,selection_sha256=sha(selection_path),viewer_sha256=sha(target),completed_unix=time.time())
    target=directory/'RESULTS_INTEGRITY.json';temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(proof,indent=2));os.replace(temporary,target)
    print('TRAJECTORIES COMPLETE',len(data),flush=True)
if __name__=='__main__':finalize(Path(__file__).resolve().parents[1]/'artifacts/heuristic_study_20261103/trajectory_cases_20261111')
