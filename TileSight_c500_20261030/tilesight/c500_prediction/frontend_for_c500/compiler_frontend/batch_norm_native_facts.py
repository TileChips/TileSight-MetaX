"""Independentable native value partition for the inference core.

Primitive sites stay in the complete LLVM graph. This helper assigns each
value site to the guarded channel-precompute phase or the always-reached output
phase; barriers, coordinates and address-only instructions are priced by their
own IR categories.
"""
from dataclasses import replace

from .parsers.value_work import demands, type_info
from ..execution_ir.schema import Expr
from .parsers.static import UnsupportedSyntax


def _need(ok, message):
    if not ok:
        raise UnsupportedSyntax('BatchNorm native work partition: ' + message)


def partition(by, ll, channels, values_per_thread=4, tile_iterations=2):
    _need(len(ll['reachable']) == 1, 'one closed core function required')
    fn = ll['reachable'][0]
    _need(tuple(fn['blocks']) == ('entry', 'if.then', 'if.end'),
         'unsupported CFG: channel guard must join before output phase')
    branches = [i for i in fn['instructions'] if i['opcode'] == 'br' and len(i['successors']) == 2]
    _need(len(branches) == 1 and branches[0]['block'] == 'entry' and
         set(branches[0]['successors']) == {'if.then', 'if.end'},
         'only the tx<channels precompute branch is registered')
    syncs = [i for i in fn['instructions'] if 'llvm.mxc.barrier' in i['callees']]
    _need(len(syncs) == 1 and syncs[0]['block'] == 'if.end',
         'one CTA barrier after guarded initialization is required')

    raw, coverage = demands(by, ll, lanes=1)
    byline = {str(i['line']): i for i in fn['instructions']}
    pre, output, guard_rows, excluded = [], [], [], []
    seen = set()
    for work in raw:
        for ref in work.source_instructions:
            ins = byline.get(ref.locator)
            _need(ins is not None, 'native value instruction source line is ambiguous')
            _need(ref.locator not in seen, 'native instruction has multiple source-value owners')
            seen.add(ref.locator)
            if ins['block'] == 'if.then':
                pre.append((work, ins))
            elif ins['block'] == 'if.end':
                output.append((work, ins))
            elif ins['block'] == 'entry' and ins['opcode']=='icmp' and ins['result'] in branches[0]['operands']:
                guard_rows.append((work,ins))
            else:
                excluded.append((work, ins))
    _need(not excluded and pre and output and len(guard_rows)==1,
         'native sites must belong to the branch predicate, guarded precompute, or post-join output')
    expected_sites = {str(ref.locator) for work in raw for ref in work.source_instructions}
    _need(seen == expected_sites, 'native work partition is not a one-to-one instruction coverage')

    def group(rows, phase, denominator):
        grouped = {}
        for work, ins in rows:
            key = (work.op_class, work.execution_dtype, work.pricing_dtype,
                   work.engine, work.semantic_flops_per_op, work.unit, work.coverage)
            grouped.setdefault(key, []).append((work, ins))
        result = []
        for ordinal, (key, members) in enumerate(sorted(grouped.items())):
            exemplar = members[0][0]
            instructions = [ins for _work, ins in members]
            count = sum(type_info(ins['text'])[1] for ins in instructions)
            refs = tuple(next(ref for work, _ins in members for ref in work.source_instructions
                              if ref.locator == str(ins['line']))
                         for ins in sorted(instructions,key=lambda item:int(item['line'])))
            # Instruction-level references are unique even when one native
            # value op is vector typed. The denominator maps static sites to
            # one source channel or one source output scalar invocation.
            result.append(replace(
                exemplar,
                id=phase+'_native_'+str(ordinal),
                numerator=count,
                denominator=denominator,
                source_instructions=refs,
                actual_count=Expr('const','i64',value=count),
                path_policy=('all 256 threads evaluate the recorded tx<channels predicate' if phase=='guard'
                             else 'one active tx<channels thread per CTA' if phase in ('scale','shift','precompute')
                             else 'post-join native work divided by exact 2 tile x 4 scalar source domain'),
            ))
        return tuple(result)

    # Split the two shared-store values by their independently closed LLVM
    # operand graphs. The shared sqrt subgraph is charged by scale; shift owns
    # only the extra quotient, multiply/subtract and its unique helper sites.
    stores = [i for i in fn['instructions'] if i['opcode']=='store' and
              i['block']=='if.then' and 'ptr addrspace(3)' in i['text']]
    _need(len(stores)==2, 'expected ordered scale/shift shared stores in the guarded block')
    definitions = {i['result']:i for i in fn['instructions'] if i['result']}
    def closure(root):
        pending=[root.removeprefix('%')];closed=set()
        while pending:
            value=pending.pop()
            if value in closed or value not in definitions:continue
            closed.add(value);ins=definitions[value]
            if ins['opcode']!='load':pending.extend(v.removeprefix('%') for v in ins['operands'])
        return closed
    scale_values=closure(stores[0]['operands'][0]);shift_values=closure(stores[1]['operands'][0])
    scale_ids={definitions[v]['id'] for v in scale_values if v in definitions}
    shift_ids={definitions[v]['id'] for v in shift_values if v in definitions}
    scale_rows=[];shift_rows=[];output_rows=[]
    for row in pre:
        (work,ins)=row
        if ins['id'] in scale_ids:scale_rows.append(row)
        elif ins['id'] in shift_ids:shift_rows.append(row)
        else:raise UnsupportedSyntax('guarded native value is not in either shared store dependency graph: '+ins['id'])
    _need(scale_rows and shift_rows and not ({i['id'] for _w,i in scale_rows}&{i['id'] for _w,i in shift_rows}),
         'scale/shift native phase ownership is empty or overlapping')
    output_rows=output
    scale_work = group(scale_rows, 'scale', 1)
    shift_work = group(shift_rows, 'shift', 1)
    guard_work = group(guard_rows, 'guard', 1)
    output_work = group(output, 'output', values_per_thread*tile_iterations)
    return {
        'guard': guard_work,
        'scale': scale_work,
        'shift': shift_work,
        'output': output_work,
        'raw': raw,
        'coverage': coverage,
        'precompute_instruction_lines': tuple(sorted(int(ins['line']) for _w,ins in pre)),
        'output_instruction_lines': tuple(sorted(int(ins['line']) for _w,ins in output)),
        'scope': 'complete LLVM instruction IDs are preserved on IR; one value owner per instruction; active precompute uses C channel threads; output uses threads x 2 serial tiles x 4 serial scalar lanes; no source/LLVM duplicate charge',
    }
