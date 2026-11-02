"""Create the historical input digest registry once; never edit results."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
sources={
 'mi':'EEG_Artifact_Removal_Overleaf_20260916_185151/figure_sources/mi_pipeline_matrix/balanced_accuracy_long.csv',
 'sleep':'paper_outputs/sleep_unified_attnsleep_deepsleepnet_v1/paired_cells.csv',
 'emotion':'paper_outputs/emotion_deap_v3_confirmation_20260926/figure_deap_v3_heterogeneity_20260927/subject_condition_effects.csv',
}
obj={'scope':'previously inspected historical aggregate input bytes; no test-result selection','sources':{task:{'filename':Path(p).name,'sha256':hashlib.sha256((root/p).read_bytes()).hexdigest()} for task,p in sources.items()}}
with (root/'benchmark_v1/historical_sources.json').open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2)
print('Historical source byte identities frozen.')
