from pathlib import Path
import os,json,sys,hashlib,time
from worker_paths import EXPERIMENTS, NATIVE_ROOT as PROJECT, private_file, private_roots
ROOT=Path(os.environ['INTERFACE_CASE_ROOT']).resolve()
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
for key,sub in {'HF_HOME':'hf','TORCH_HOME':'torch','TORCH_EXTENSIONS_DIR':'torch_extensions','TRITON_CACHE_DIR':'triton','NUMBA_CACHE_DIR':'numba','XDG_CACHE_HOME':'xdg','MPLCONFIGDIR':'matplotlib','TMPDIR':'tmp','CUDA_CACHE_PATH':'cuda'}.items():
 os.environ[key]=str(ROOT/'cache'/sub)
 (ROOT/'cache'/sub).mkdir(parents=True,exist_ok=True)
os.environ['FLEX_GEMM_AUTOTUNE_CACHE_PATH']=str(ROOT/'cache/flex_gemm_autotune.json')
sys.path.insert(0,str(ROOT/'vendor/python'))
def save_json(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def read_json(path):return json.loads(Path(path).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def isolate_prediction(block_b=False):
 denied = private_roots()
 forbidden=[PROJECT/'scoring_only', PROJECT/'inputs', PROJECT/'outputs', PROJECT/'experiments/interface_rules_v1/selection_private.json', ROOT.parent/'selection_private.json', ROOT/'scoring_only',EXPERIMENTS]
 forbidden += [ROOT/'reports/final_score.json',ROOT.parent/'reports/summary.json',ROOT.parent/'reports/summary.csv']
 forbidden += [ROOT/'reports/rule_revision_v1/score.json', ROOT/'reports/rule_revision_v1/visible_alignment.json', ROOT.parent/'reports/rule_revision_v1/summary.json', ROOT.parent/'reports/rule_revision_v1/summary.csv', ROOT.parent/'reports/rule_revision_v1/README.md', ROOT.parent/'reports/B_parts/display_scale_verification.json', ROOT.parent/'reports/B_parts/GT_holes_same_scale.png']
 for other in ROOT.parent.glob('case_*'):
  if other.resolve()!=ROOT:forbidden.append(other)
 if block_b:forbidden += [ROOT/'inputs/B_full.ply',ROOT/'inputs/B_fit.json',ROOT/'inputs/B_surface.npz']
 from joinable_workspace_guard_v1 import authorized_workspace,forbidden_path
 authorized=authorized_workspace(ROOT)
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  try:p=Path(os.fsdecode(args[0])).resolve()
  except (ValueError,OSError):return
  if private_file(p, denied) or forbidden_path(p,forbidden,authorized,EXPERIMENTS):raise PermissionError(f'Prediction may not access scoring/source geometry: {p}')
 sys.addaudithook(audit)
 return [str(x) for x in forbidden]
def require_gpu_authorization():
 state=read_json(ROOT/'reports/status.json')
 if not state.get('gpu_work_authorized',False):raise RuntimeError('GPU work is paused by user; no model loaded.')
def cpu_python():return os.environ.get('AMODAL_MATE_CPU_PYTHON',sys.executable)

def require_legacy_image_registration(stage):
 """Retired pipeline guard: keep historical code, prevent accidental reuse."""
 protocol=ROOT/'protocols/current_pipeline.json'
 if protocol.exists() and not read_json(protocol).get('legacy_image_registration_allowed',True):
  entry=read_json(protocol).get('entrypoint','scripts/axis_from_raw.py')
  raise RuntimeError(f'{stage}: image-based assembly placement is retired by the current user protocol. Use {entry}; old outputs remain read-only history.')

def trellis_input_crop():
 p=ROOT/"inputs/trellis_crop_override.json"
 return read_json(p if p.exists() else ROOT/"inputs/observation.json")["fixed_crop_xyxy"]
