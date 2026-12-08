import copy
import os
import math
from pathlib import Path
from .util import digest, strict_json, file_hash

ROLES = ("proposer", "solver", "critic", "reformulator", "reformulation_critic", "blind_solver", "reviewer", "consolidator")
DEFAULTS = {
    "schema": 1, "experiment": "pilot", "purpose": "learning", "master_seed": 71403, "backend": "http",
    "storage": "runs", "episodes": 128, "branches": 4, "generations": 1, "generation": 0,
    "models": {}, "roles": {},
    "seeding": {"strategy": "concepts", "concepts": ["ratios", "invariants", "geometry", "counting", "logic", "symmetry"], "min_terms": 2, "max_terms": 4, "questions_file": None,
                "initial_thought": None, "thought_scope": "first_round", "tokenizer_command": None, "min_tokens": 4, "max_tokens": 64,
                "supplied_offset": 0, "supplied_round_stride": 0},
    "sampling": {"temperature": 0.8, "top_p": 0.95},
    "limits": {"generated_tokens": 1000000, "evaluation_tokens": 300000, "wall_seconds": 86400,
               "disk_bytes": 20000000000, "timeout_seconds": 600, "max_attempts": 2, "retry_delay_seconds": 1},
    "selection": {"support": 3, "policy": "v2", "control_repairs": 1, "review_all": False, "vote_fraction": None},
    "training": {"mode": "lora", "target": "final_with_derivation", "min_examples": 16,
                 "max_supervised_tokens": 32768, "recipe": {}, "label_inspector": None, "require_mask_audit": True},
    "evaluation": {"suite": None, "quarantine": None, "decision": "report_only", "max_tokens": 1024, "source_run": None,
                   "overlap_policy": "exact", "overlap_threshold": 0.8, "overlap_min_tokens": 12,
                   "approval_threshold": 0.8, "approval_questions": None, "approval_repeats": 1, "approval_source": "configured",
                   "approval_rubric": "Approve only a clear improvement in correctness, valid reasoning and completeness over the parent. A tie or an unverifiable claim is uncertain.",
                   "minimum_gain": 0.01, "bootstrap_draws": 10000},
    "execution": {"backend": "auto", "reserve_mib": 2048, "max_memory_mib": None},
    "review": {"rubric": "dream-content-v1", "dimensions": ["creative", "technical", "philosophical", "brutal", "moral", "amoral"]},
    "study": {"family": "topic_learning", "class": "guided_learning", "strands": 1, "iterations": 1, "strand": 0, "condition": "baseline", "conditions": {"baseline": {}},
              "policy": "report_only", "continuation": "none", "cumulative_datasets": [], "manage_initial_worker": False},
}
MODEL_KEYS = {"url", "model", "variant", "fingerprint", "base_fingerprint", "lora_options", "ara_projection", "bearer_token_env", "bearer_token_file", "package", "candidate_url", "candidate_model", "metadata_files"}
RECIPE_KEYS = {"validate", "plan", "train", "resume", "receipt", "output_options", "gpu_required", "native_binary_sha256", "candidate_server"}


def merge(default, given, prefix=""):
    if not isinstance(given, dict):
        raise ValueError(prefix + " must be an object")
    unknown = set(given) - set(default)
    if unknown:
        raise ValueError("unknown configuration keys: " + prefix + ", ".join(sorted(unknown)))
    result = copy.deepcopy(default)
    for key, value in given.items():
        if isinstance(default[key], dict) and key not in ("models", "roles", "recipe", "conditions"):
            result[key] = merge(default[key], value, prefix + key + ".")
        else:
            result[key] = value
    return result


def load(path):
    path = Path(path).resolve()
    cfg = merge(DEFAULTS, strict_json(path.read_text()))
    cfg["storage"] = str((path.parent / cfg["storage"]).resolve())
    for field in ("episodes", "branches", "generations"):
        if type(cfg[field]) is not int or cfg[field] < 1:
            raise ValueError(field + " must be a positive integer")
    if cfg["schema"] != 1 or cfg["backend"] not in ("http", "fake"):
        raise ValueError("unsupported schema or backend")
    if cfg['purpose'] not in ('learning','diagnostic','observation','evaluation'):
        raise ValueError('unknown experiment purpose')
    source=cfg['evaluation']['source_run']
    if source is not None and (not isinstance(source,str) or len(source)!=20 or any(c not in '0123456789abcdef' for c in source)):
        raise ValueError('evaluation.source_run requires a run ID')
    if (cfg['purpose']=='evaluation')!=(source is not None):
        raise ValueError('evaluation-only runs require an explicit source update')
    if cfg['branches']>1024:raise ValueError('branches must be in 1..1024')
    support=cfg['selection']['support']
    if type(support) is not int or not 1<=support<=(1024 if cfg['purpose']=='observation' else cfg['branches']):
        raise ValueError('selection support must lie within the candidate count')
    if cfg['purpose']!='observation' and cfg['selection']['policy']=='v2' and cfg['branches']!=4:
        raise ValueError('four-candidate v2 policy requires four branches; select v3 for larger ensembles')
    if cfg["selection"]["policy"] not in ('v2','v3') or cfg["selection"]["control_repairs"] not in (0, 1):
        raise ValueError("unsupported selection policy or repair count")
    fraction=cfg['selection']['vote_fraction']
    if cfg['selection']['policy']=='v3':
        if fraction is None:fraction=cfg['selection']['vote_fraction']=0.75
        if type(fraction) not in (int,float) or not math.isfinite(fraction) or not 0.5<fraction<=1:
            raise ValueError('v3 vote_fraction must lie in (0.5,1]')
    elif fraction is not None:raise ValueError('vote_fraction requires the v3 policy')
    if type(cfg['selection']['review_all']) is not bool:raise ValueError('review_all must be boolean')
    if cfg["training"]["mode"] not in ("lora", "ara", "full"):
        raise ValueError("unknown native training mode")
    if cfg["training"]["target"] not in ("final_with_derivation", "answer_only", "reasoning_plus_final"):
        raise ValueError("unknown training target")
    if cfg["evaluation"]["decision"] not in ("report_only", "self_approval"):
        raise ValueError("independent automatic promotion is not yet qualified; use report_only or self_approval")
    for name, value in cfg["limits"].items():
        if type(value) is not int or value < 1:
            raise ValueError("limits." + name + " must be a positive integer")
    for key in ('temperature','top_p'):
        value=cfg['sampling'][key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or (key=='top_p' and not 0<value<=1):
            raise ValueError('invalid sampling.'+key)
    threshold=cfg['evaluation']['approval_threshold']
    if isinstance(threshold,bool) or not isinstance(threshold,(int,float)) or not math.isfinite(threshold) or not 0<=threshold<=1 or type(cfg['evaluation']['bootstrap_draws']) is not int or cfg['evaluation']['bootstrap_draws']<100:
        raise ValueError('invalid evaluation threshold/bootstrap settings')
    if type(cfg['evaluation']['approval_repeats']) is not int or not 1<=cfg['evaluation']['approval_repeats']<=32:
        raise ValueError('approval_repeats must be in 1..32')
    rubric=cfg['evaluation']['approval_rubric']
    if not isinstance(rubric,str) or not rubric.strip() or len(rubric)>16384:raise ValueError('invalid approval_rubric')
    if cfg['evaluation']['approval_source'] not in ('configured','parent','candidate','original'):raise ValueError('invalid approval_source')
    for name in ("min_examples", "max_supervised_tokens"):
        if type(cfg["training"][name]) is not int or cfg["training"][name] < 1:
            raise ValueError("training." + name + " must be positive")
    if type(cfg['training']['require_mask_audit']) is not bool:raise ValueError('require_mask_audit must be boolean')
    inspector=cfg['training']['label_inspector']
    if inspector is not None:
        if not isinstance(inspector,list) or not inspector or not all(isinstance(s,str) and s for s in inspector):raise ValueError('invalid native label_inspector')
        if inspector[0]=='ssh':
            if len(inspector)!=4:raise ValueError('SSH label_inspector requires host, helper, package')
        else:
            if len(inspector)!=2:raise ValueError('local label_inspector requires helper and package')
            inspector[:]=[str((path.parent/p).resolve()) for p in inspector]
    recipe = cfg["training"]["recipe"]
    if not isinstance(recipe, dict) or set(recipe) - RECIPE_KEYS:
        raise ValueError("unknown native recipe keys")
    for name in ("validate", "plan", "train", "resume"):
        if name in recipe and (not isinstance(recipe[name], list) or not recipe[name] or
                               not all(isinstance(v, str) for v in recipe[name])):
            raise ValueError("native commands must be nonempty argument arrays")
    if recipe.get('candidate_server'):
        server=recipe['candidate_server']
        if not isinstance(server,dict) or set(server)!={'binary','config'}:
            raise ValueError('candidate_server requires native binary and template config paths')
        for key in ('binary','config'):server[key]=str((path.parent/server[key]).resolve())
    if cfg["execution"]["backend"] not in ("auto", "cpu", "gpu"):
        raise ValueError("execution.backend must be auto, cpu or gpu")
    if set(cfg["roles"]) - set(ROLES):
        raise ValueError("unknown model role")
    for name, model in cfg["models"].items():
        if not isinstance(model, dict) or set(model) - MODEL_KEYS:
            raise ValueError("unknown model profile keys: " + name)
        if not model.get("model") or not model.get("fingerprint"):
            raise ValueError("model name and immutable fingerprint required: " + name)
        if cfg["backend"] == "http" and not model.get("url", "").startswith(("http://", "https://")):
            raise ValueError("HTTP model requires an absolute endpoint URL")
        for key in ("bearer_token_file", "package", "lora_options", "ara_projection"):
            if model.get(key):
                model[key] = str((path.parent / model[key]).resolve())
        if model.get('package'):
            package=Path(model['package']);storage=Path(cfg['storage'])
            if package==storage or package in storage.parents or storage in package.parents:
                raise ValueError('run storage and immutable model package trees must be disjoint')
        if model.get('metadata_files'):
            model['metadata_files']=[str((path.parent/p).resolve()) for p in model['metadata_files']]
    if not cfg["models"]:
        raise ValueError("at least one model profile required")
    first = next(iter(cfg["models"]))
    for role in ROLES:
        role_cfg = cfg["roles"].setdefault(role, {})
        if not isinstance(role_cfg, dict) or set(role_cfg) - {"model", "max_tokens", "temperature", "enable_thinking", "instruction", "input_mode"}:
            raise ValueError("unknown role options: " + role)
        role_cfg.setdefault("model", first)
        role_cfg.setdefault("max_tokens", 1024 if role in ("solver", "blind_solver") else 384)
        if role_cfg["model"] not in cfg["models"] or type(role_cfg["max_tokens"]) is not int or role_cfg["max_tokens"] < 1:
            raise ValueError("invalid role model/token limit: " + role)
        if 'enable_thinking' in role_cfg and type(role_cfg['enable_thinking']) is not bool:
            raise ValueError('enable_thinking must be boolean')
        if role_cfg.get('input_mode','chat') not in ('chat','raw'):
            raise ValueError('input_mode must be chat or raw')
        if 'instruction' in role_cfg and (not isinstance(role_cfg['instruction'],str) or len(role_cfg['instruction'])>16384):
            raise ValueError('instruction must be a bounded string')
    strategy = cfg["seeding"]["strategy"]
    thought=cfg['seeding']['initial_thought']
    if thought is not None and (not isinstance(thought,str) or not thought.strip() or len(thought)>8192):
        raise ValueError('initial_thought must be null or a nonempty bounded string')
    if cfg['seeding']['thought_scope'] not in ('first_round','every_round'):
        raise ValueError('unknown thought_scope')
    if thought is not None and strategy=='supplied':
        raise ValueError('initial_thought applies to generated question discovery, not supplied questions')
    if strategy not in ("concepts", "random_tokens_text", "supplied", "unseeded"):
        raise ValueError("strategy unavailable: " + strategy + "; exact token/activation hooks require native qualification")
    if strategy=='unseeded' and cfg['purpose']!='observation':
        raise ValueError('unseeded continuation currently requires purpose=observation')
    if strategy == "concepts":
        terms = cfg["seeding"]["concepts"]
        lo, hi = cfg["seeding"]["min_terms"], cfg["seeding"]["max_terms"]
        if not isinstance(terms, list) or not all(isinstance(t, str) and t for t in terms) or not 1 <= lo <= hi <= len(set(terms)):
            raise ValueError("invalid concept pool or sample size")
    if strategy == "random_tokens_text":
        command=cfg['seeding']['tokenizer_command']
        if not isinstance(command,list) or not command or not all(isinstance(s,str) and s for s in command):
            raise ValueError('random-token seeding requires an explicit native tokenizer_command')
        if command[0]=='ssh':
            if len(command)!=4:raise ValueError('SSH tokenizer command is [ssh, host, helper, package]')
        else:
            if len(command)!=2:raise ValueError('local tokenizer command is [helper, package]')
            command[:]=[str((path.parent/p).resolve()) for p in command]
        lo,hi=cfg['seeding']['min_tokens'],cfg['seeding']['max_tokens']
        if type(lo) is not int or type(hi) is not int or not 4<=lo<=hi<=64:
            raise ValueError('random-token count range must lie in 4..64')
    if strategy == "supplied":
        if not cfg["seeding"]["questions_file"]:
            raise ValueError("supplied questions require questions_file")
        cfg["seeding"]["questions_file"] = str((path.parent / cfg["seeding"]["questions_file"]).resolve())
    for field in ('supplied_offset','supplied_round_stride'):
        if type(cfg['seeding'][field]) is not int or cfg['seeding'][field]<0:
            raise ValueError('seeding.'+field+' must be a nonnegative integer')
    stride=cfg['seeding']['supplied_round_stride']
    if stride and (strategy!='supplied' or stride<cfg['episodes']):
        raise ValueError('supplied_round_stride requires supplied questions and must cover the whole batch')
    if type(cfg['study']['manage_initial_worker']) is not bool:
        raise ValueError('study.manage_initial_worker must be boolean')
    if cfg['study']['manage_initial_worker'] and (cfg['purpose']!='learning' or not recipe.get('candidate_server')):
        raise ValueError('manage_initial_worker requires learning with a native candidate_server')
    if type(cfg['generation']) is not int or cfg['generation'] < 0:
        raise ValueError("generation must be a nonnegative integer")
    for field in ('strands','iterations'):
        if type(cfg['study'][field]) is not int or cfg['study'][field]<1:
            raise ValueError('study.'+field+' must be positive')
    if cfg['study']['class'] not in ('guided_learning','chat_dreaming','bare_continuation'):
        raise ValueError('unknown experiment class')
    if cfg['study']['class']=='bare_continuation' and cfg['roles']['solver'].get('input_mode')!='raw':
        raise ValueError('bare continuation requires completion API and a raw-configured worker')
    if cfg['study']['policy'] not in ('report_only','fixed_lineage','self_approval') or cfg['study']['continuation'] not in ('none','cumulative_refit'):
        raise ValueError('unsupported study policy or continuation semantics')
    if not isinstance(cfg['study']['cumulative_datasets'],list):raise ValueError('cumulative_datasets must be a list')
    for source in cfg['study']['cumulative_datasets']:
        if not isinstance(source,dict) or set(source)!={'dataset','manifest'}:raise ValueError('cumulative sources require dataset and manifest')
        for key in source:source[key]=str((path.parent/source[key]).resolve())
    if cfg['study']['cumulative_datasets'] and cfg['study']['continuation']!='cumulative_refit':
        raise ValueError('inherited data requires explicit cumulative_refit semantics')
    if cfg['evaluation']['overlap_policy'] not in ('exact','template_similarity'):
        raise ValueError('unsupported overlap_policy')
    threshold=cfg['evaluation']['overlap_threshold'];minimum=cfg['evaluation']['overlap_min_tokens']
    if type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<threshold<=1:
        raise ValueError('overlap_threshold must lie in (0,1]')
    if type(minimum) is not int or minimum<3:raise ValueError('overlap_min_tokens must be at least three')
    for key in ("suite", "quarantine", "approval_questions"):
        if cfg["evaluation"][key]:
            cfg["evaluation"][key] = str((path.parent / cfg["evaluation"][key]).resolve())
    if cfg['evaluation']['approval_questions']:
        rows=[strict_json(line) for line in Path(cfg['evaluation']['approval_questions']).read_text().splitlines() if line.strip()]
        if not rows or len(rows)>512 or any(not isinstance(row,dict) or set(row)-{'question','id','domain','family'} or not isinstance(row.get('question'),str) or not row['question'].strip() or len(row['question'])>16384 for row in rows):
            raise ValueError('approval_questions requires 1..512 question records without answer labels')
    inputs=[p for p in (cfg['evaluation']['suite'],cfg['evaluation']['quarantine'],cfg['evaluation']['approval_questions'],cfg['seeding']['questions_file']) if p]
    inputs.extend(p for source in cfg['study']['cumulative_datasets'] for p in source.values())
    cfg['_input_hashes']={p:file_hash(p) for p in inputs}
    for p in recipe.get('candidate_server',{}).values():
        if Path(p).is_file():cfg['_input_hashes'][p]=file_hash(p)
    for model in cfg['models'].values():
        cfg['_input_hashes'].update({p:file_hash(p) for p in model.get('metadata_files',[]) if Path(p).is_file()})
        if model.get('lora_options') and Path(model['lora_options']).is_file():
            from .native import adapter_manifest
            options=Path(model['lora_options'])
            cfg['_input_hashes'].update(adapter_manifest(options,options.parent))
        if model.get('ara_projection') and Path(model['ara_projection']).is_file():
            cfg['_input_hashes'][model['ara_projection']]=file_hash(model['ara_projection'])
    cfg['_implementation']=implementation()
    cfg['_working_directory']=str(Path.cwd())
    return cfg


def verify_inputs(cfg):
    if any(file_hash(path)!=expected for path,expected in cfg.get('_input_hashes',{}).items()):
        raise ValueError('pinned input file changed; create a new run')
    if cfg.get('_implementation') and cfg['_implementation']!=implementation():
        raise ValueError('Dreamer implementation changed; use a new run rather than reusing cached decisions')


def implementation():
    root=Path(__file__).parent
    return digest({p.name:file_hash(p) for p in sorted(root.glob('*.py'))})


def identity(cfg):
    return digest(cfg)


def token(model):
    if model.get("bearer_token_env"):
        value = os.environ.get(model["bearer_token_env"])
        if not value:
            raise ValueError("missing credential environment variable")
        return value
    if model.get("bearer_token_file"):
        return Path(model["bearer_token_file"]).read_text().strip()
    return None
