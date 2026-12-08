"""Study planning is separate from binding a later round to actual trained output."""
import copy
from .util import atomic, digest, seed


def plan(cfg,output):
    from pathlib import Path
    output=Path(output).resolve()
    records=[]
    for strand in range(cfg['study']['strands']):
        strand_seed=seed(cfg['master_seed'],cfg['experiment'],'independent-strand',strand)
        for condition,overrides in cfg['study']['conditions'].items():
            if not isinstance(overrides,dict) or set(overrides)-{'sampling','seeding','roles'}:
                raise ValueError('condition overrides currently support sampling, seeding and roles')
            base=copy.deepcopy(cfg)
            base['master_seed']=strand_seed
            base['study'].update(strand=strand,condition=condition,strands=1,iterations=1,cumulative_datasets=[])
            for section,values in overrides.items():
                if not isinstance(values,dict) or set(values)-set(base[section]):
                    raise ValueError('unknown study condition options')
                if section=='roles':
                    for role,settings in values.items():base['roles'][role].update(settings)
                else:base[section].update(values)
            if base['seeding']['strategy'] not in ('concepts','supplied','unseeded','random_tokens_text'):
                raise ValueError('study condition requires an unavailable native seeding hook: '+condition)
            parent=None
            for iteration in range(cfg['study']['iterations']):
                job=digest([cfg['experiment'],strand,condition,iteration,strand_seed])[:20]
                records.append({'job':job,'strand':strand,'condition':condition,'generation':iteration,'master_seed':strand_seed,
                                'parent_job':parent,'parent':'immutable_original' if iteration==0 else 'requires_actual_candidate_binding',
                                'status':'ready_for_profile' if iteration==0 else 'waiting_for_parent',
                                'replay_scope':f'{strand}/{condition}', 'config_digest':digest(base)})
                if iteration==0:
                    first=copy.deepcopy(base)
                    first.pop('_input_hashes',None)
                    first.pop('_implementation',None)
                    first['generation']=0
                    atomic(output/(job+'.json'),first)
                parent=job
    manifest={'schema':1,'experiment':cfg['experiment'],'strands':cfg['study']['strands'],
              'iterations':cfg['study']['iterations'],'conditions':list(cfg['study']['conditions']),
              'jobs':records,'note':'Only first-round profiles are executable; later rounds require verified native candidate binding. Strands are independent replication units.'}
    atomic(output/'study-plan.json',manifest)
    return manifest
