"""Publish verified replay cases with their frozen comparison-cell mapping."""
import json
from pathlib import Path
from eval.heuristic_trajectory_finalize import finalize,sha

def main():
    root=Path(__file__).resolve().parents[1]/'artifacts/heuristic_study_20261103/nonfc_trajectory_cases_20261112'
    finalize(root)
    selection=json.loads((root/'selection.json').read_text());path=root/'viewer_data.json';data=json.loads(path.read_text())
    data.update(views=selection['views'],scope=selection['scope'])
    ids={c['id']:c for c in data['cases']}
    for view in data['views'].values():
        for ref in view['refs']:assert ids[ref['id']]['arm']==view['arm'] and ids[ref['id']]['policy']==view['policy']
    path.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    proofpath=root/'RESULTS_INTEGRITY.json';proof=json.loads(proofpath.read_text());proof.update(viewer_sha256=sha(path),comparison_cells=len(data['views']),all_cases_match_selected_arm=True,selection_source_sha256=selection['selection_sha256'])
    proofpath.write_text(json.dumps(proof,indent=2));print('Verified selected-arm mappings:',len(data['views']))
if __name__=='__main__':main()
