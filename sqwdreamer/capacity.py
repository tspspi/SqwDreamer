"""Provisional scheduling scenarios from saved end-to-end measurements."""
import datetime
import json
import math
import time
from .reporting import wilson


def collection_seconds(store,rid):
    total=0.0;started=None
    for row in store.db.execute("SELECT time,payload FROM events WHERE run_id=? AND kind='state' ORDER BY id",(rid,)):
        value=json.loads(row['payload'])
        collecting=value.get('stage')=='collecting' and value.get('status')=='running'
        if collecting and started is None:started=row['time']
        elif not collecting and started is not None:
            total+=max(0,row['time']-started);started=None
    return total


def training_calibration(path):
    rows=[];timing=None
    with open(path) as source:
        for line in source:
            try:value=json.loads(line)
            except ValueError:continue
            if value.get('event')=='row':rows.append(value)
            if value.get('timing'):timing=value['timing']
    supervised=sum(row.get('row_tokens',0) for row in rows)
    if not timing or supervised<1 or timing.get('rows_seconds',0)<=0:
        raise ValueError('native log lacks measured supervised rows/timing')
    return {'measured_supervised_tokens':supervised,'measured_rows':len(rows),'measured_row_seconds':timing['rows_seconds'],
            'seconds_per_supervised_token':timing['rows_seconds']/supervised,
            'scope':'observed recipe only; sequence length, batch shape, update count, device and precision must be matched by a representative pilot'}


def estimate(store,rid,deadline,episodes=None,accepted=None,supervised_tokens=None,native_log=None,
             evaluation_seconds=1800,cleanup_seconds=900,margin=2.0):
    timestamp=datetime.datetime.fromisoformat(deadline)
    if timestamp.tzinfo is None:raise ValueError('deadline must include its UTC offset')
    if margin<1 or min(evaluation_seconds,cleanup_seconds)<0:raise ValueError('invalid planning margins')
    available=max(0,timestamp.timestamp()-time.time())
    items=store.episodes(rid)
    complete=[ep for ep in items if ep.get('decision')]
    count=sum(ep['decision'].get('selected') is not None for ep in complete)
    measured=collection_seconds(store,rid)
    result={'run':rid,'deadline':deadline,'available_seconds':available,'completed_episodes':len(complete),
            'accepted':count,'measured_collection_seconds':measured,'acceptance_interval':wilson(count,len(complete)),
            'planning_margin':margin,'evaluation_reserve_seconds':evaluation_seconds,'cleanup_reserve_seconds':cleanup_seconds,
            'scope':'provisional linear scenario, not a measured overnight capacity or confidence interval'}
    if not complete or measured<=0:
        return dict(result,estimable=False,reason='no completed timed collection pilot')
    per_episode=measured/len(complete)
    if accepted is not None:
        if accepted<1:raise ValueError('accepted target must be positive')
        if not count:return dict(result,estimable=False,reason='no accepted examples observed; do not lower selection thresholds')
        episodes=math.ceil(accepted*len(complete)/count)
    if episodes is None or episodes<1:raise ValueError('positive episode or accepted-example target required')
    training=0
    if supervised_tokens is not None:
        if supervised_tokens<1 or not native_log:raise ValueError('training scenario requires positive target tokens and a native timing log')
        calibration=training_calibration(native_log)
        training=calibration['seconds_per_supervised_token']*supervised_tokens
        result['training_calibration']=calibration
        result['target_supervised_tokens']=supervised_tokens
    raw=per_episode*episodes+training
    planned=raw*margin+evaluation_seconds
    usable=max(0,available-cleanup_seconds)
    result.update(estimable=True,target_episodes=episodes,collection_seconds_per_episode=per_episode,
                  projected_collection_seconds=per_episode*episodes,projected_training_seconds=training,
                  planned_seconds_per_round=planned,rounds_within_window=math.floor(usable/planned) if planned else 0,
                  warning='Acceptance from a small pilot is uncertain. This omits new compilation/cold-start costs and shape-dependent scaling. Qualify the actual batch before launch.')
    return result
