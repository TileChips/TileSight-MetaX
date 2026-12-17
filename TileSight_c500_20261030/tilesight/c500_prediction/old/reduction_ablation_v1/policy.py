"""Predeclared deletion-only policies, independent of target timing values."""
from dataclasses import replace
from tilesight.modeling.program.options import LatencyTable

VARIANTS = {
    'baseline': (),
    'drop_smem60': ('smem_read',),
    'drop_compute1': ('compute',),
    'drop_both': ('smem_read', 'compute'),
    'drop_both_and_store1': ('smem_read', 'compute', 'smem_write'),
}
POLICY = {
    'schema': 'reduction-floor-ablation.1',
    'variants': VARIANTS,
    'operation': 'delete specified Context LatencyEntry rows; no replacement zero-cost nodes',
    'unchanged': ['Program bytes', 'C500/profile/loader', 'Options and capacities',
                  'Context fields except latency_table_digest', 'barrier completion floor',
                  'traffic/bandwidth', 'work counts', 'auto1', 'full-bound arg path'],
    'primary_question': 'drop_both: remove SMEM read60 and Compute1, retain separate SMEM write1',
    'secondary_question': 'drop_both_and_store1 additionally removes the SMEM write1 floor',
    'target_timing_fit': False, 'publish_current': False,
}

def apply_variant(context, name):
    if name not in VARIANTS:
        raise ValueError('unknown ablation variant')
    entries = context.latency_table.entries
    if len(entries) != 4:
        raise ValueError('expected exactly four frozen baseline latency entries')
    roles = {}
    for e in entries:
        if e.kind == 'sync': role = 'barrier'
        elif e.kind == 'compute': role = 'compute'
        elif e.kind == 'load' and e.source == 'smem' and e.destination == 'register': role = 'smem_read'
        elif e.kind == 'store' and e.destination == 'smem': role = 'smem_write'
        else: raise ValueError('unrecognized baseline latency entry')
        if role in roles or e.unit != 'cycle' or e.measured_quantity != 'completion_latency':
            raise ValueError('ambiguous/non-completion latency entry')
        roles[role] = e
    if set(roles) != {'barrier','compute','smem_read','smem_write'}:
        raise ValueError('incomplete baseline latency roles')
    if roles['compute'].latency != 1 or roles['smem_write'].latency != 1 or roles['smem_read'].latency != 60:
        raise ValueError('unexpected frozen baseline cycle values')
    removed = VARIANTS[name]
    new = replace(context, latency_table=LatencyTable(tuple(e for e in entries if e not in [roles[r] for r in removed])))
    a,b = context.canonical(),new.canonical()
    if {k:v for k,v in a.items() if k != 'latency_table_digest'} != {k:v for k,v in b.items() if k != 'latency_table_digest'}:
        raise ValueError('non-latency Context field drift')
    return new, {'variant': name, 'removed_roles': removed,
                 'removed_entries': [roles[r].canonical() for r in removed],
                 'remaining_entries': [e.canonical() for e in new.latency_table.entries],
                 'ordinary_throughput_and_bandwidth_service_retained': True,
                 'no_target_values_used': True}
