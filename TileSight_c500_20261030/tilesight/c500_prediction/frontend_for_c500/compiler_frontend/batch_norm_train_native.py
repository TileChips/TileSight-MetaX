"""Closed native facts for the archived 128-thread BatchNorm training core."""
from .parsers.static import UnsupportedSyntax

_EXCHANGE = {'llvm.mxc.bsm.bpermute', 'llvm.mxc.update.shfl.i32'}
_LANE = {'llvm.mxc.mbcnt.lo', 'llvm.mxc.mbcnt.hi'}


def describe(ll):
    if len(ll['reachable']) != 1:
        raise UnsupportedSyntax('BatchNorm training native domain requires one reachable core')
    fn = ll['reachable'][0]
    ins = fn['instructions']
    calls = [x for x in ins if set(x['callees']) & _EXCHANGE]
    lanes = [x for x in ins if set(x['callees']) & _LANE]
    barriers = [x for x in ins if 'llvm.mxc.barrier' in x['callees']]
    if len(calls) != 14 or len(lanes) != 8 or len(barriers) != 5:
        raise UnsupportedSyntax('BatchNorm training must contain two seven-call 128-thread helpers and five CTA rounds')
    if any('llvm.mxc.bsm.bpermute' not in calls[k]['callees'] for k in (0, 1, 7, 8)):
        raise UnsupportedSyntax('each 128-thread helper must begin with its two shared-XOR exchanges')
    if any('llvm.mxc.update.shfl.i32' not in calls[k]['callees'] for k in (2, 3, 4, 5, 6, 9, 10, 11, 12, 13)):
        raise UnsupportedSyntax('128-thread helper DPP call order differs from the registered closed rule')
    if not (barriers[0]['line'] < barriers[1]['line'] < barriers[2]['line'] < barriers[3]['line'] < barriers[4]['line']):
        raise UnsupportedSyntax('collective barrier source order is ambiguous')

    defs = {x['result']: x for x in ins if x['result']}

    def closure(values):
        seen = set()
        stack = [v.removeprefix('%') for v in values]
        while stack:
            key = stack.pop()
            if key in seen or key not in defs:
                continue
            seen.add(key)
            stack.extend(v.removeprefix('%') for v in defs[key]['operands'])
        return seen

    lane_groups = []
    for start in (0, 7):
        # The two bpermute source coordinates must account for exactly four
        # distinct mbcnt sites. This is a data-flow check, not source order alone.
        route = closure(calls[start]['operands'] + calls[start + 1]['operands'])
        found = tuple(x for x in lanes if x['result'] in route)
        if len(found) != 4:
            raise UnsupportedSyntax('each collective must own four disjoint lane-id sites')
        lane_groups.append(found)
    if {x['id'] for x in lane_groups[0]} & {x['id'] for x in lane_groups[1]}:
        raise UnsupportedSyntax('collective lane-id ownership overlaps')
    if set(x['id'] for group in lane_groups for x in group) != {x['id'] for x in lanes}:
        raise UnsupportedSyntax('unowned native lane-id site')
    if not (calls[6]['line'] < barriers[2]['line'] < calls[7]['line']):
        raise UnsupportedSyntax('source workspace-reuse barrier is not between the two collectives')
    return {'function': fn, 'calls': (tuple(calls[:7]), tuple(calls[7:])),
            'lane_sites': tuple(lane_groups), 'barriers': tuple(barriers),
            'scope': 'two source-ordered 128-participant AllReduce macros; one source workspace-reuse CTA barrier; barrier rounds never multiplied by threads'}
