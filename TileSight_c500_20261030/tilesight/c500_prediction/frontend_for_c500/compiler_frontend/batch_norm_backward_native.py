"""Closed LLVM evidence checks for the archived BatchNorm backward core."""
from .parsers.static import UnsupportedSyntax
from .batch_norm_train_native import describe as describe_collectives


def _need(value, message):
    if not value:
        raise UnsupportedSyntax('BatchNorm backward LLVM: ' + message)


def describe(ll, parameters, dtype, length):
    if len(ll['reachable']) != 1:
        raise UnsupportedSyntax('BatchNorm backward requires one reachable compiled core')
    fn = ll['reachable'][0]
    ins = fn['instructions']
    _need(fn['parameters'] == tuple(x + '.coerce' for x in parameters),
          'LLVM formal pointer order differs from actual MACA and TIR')
    collective = describe_collectives(ll)
    defs = {x['result']: x for x in ins if x['result']}

    def root(value, seen=()):
        if value in seen or value not in defs:
            return value
        item = defs[value]
        if item['opcode'] == 'getelementptr' and item['operands']:
            return root(item['operands'][0], seen + (value,))
        return value

    def closure(value):
        seen, stack = set(), [value]
        while stack:
            item = stack.pop()
            if item in seen or item not in defs:
                continue
            seen.add(item)
            stack.extend(defs[item]['operands'])
        return [defs[x] for x in seen if x in defs]

    stores = [x for x in ins if x['opcode'] == 'store' and len(x['operands']) == 2]
    by_root = {}
    for item in stores:
        by_root.setdefault(root(item['operands'][1]), []).append(item)
    _need(len(by_root.get('grad_bias.coerce', ())) == 1 and
          len(by_root.get('grad_weight.coerce', ())) == 1 and
          len(by_root.get('grad_x.coerce', ())) >= 1,
          'the three output roots must have actual SSA stores')
    loads = [x for x in ins if x['opcode'] == 'load' and x['operands']]
    loaded = {root(x['operands'][0]) for x in loads}
    _need({'grad_out.coerce', 'x.coerce', 'weight.coerce', 'mean.coerce', 'rstd.coerce'} <= loaded,
          'compiled core does not load all five bound public inputs')
    carries = [x for x in ins if x['opcode'] == 'phi' and x['representation_type'] == 'float' and
               any(token in str(x['result']) for token in ('do_frag', 'do_xhat_frag'))]
    if length == 8192:
        _need(len(carries) == 2 and
              len([x for x in ins if x['opcode'] == 'phi' and x['representation_type'] == 'i64']) == 2 and
              len([x for x in ins if x['opcode'] == 'br']) == 4,
              'L8192 LLVM must retain both serial loop CFGs and two FP32 carry PHIs')
        expected_loads = 12  # eight source reduction sites plus four output unroll sites
    elif length == 4096:
        _need(not carries and
              len([x for x in ins if x['opcode'] == 'phi' and x['representation_type'] == 'i64']) == 1 and
              len([x for x in ins if x['opcode'] == 'br']) == 2,
              'L4096 LLVM must expand the reduction carry chain and retain the output loop CFG')
        expected_loads = 36  # 32 fully expanded reduction sites plus four output unroll sites
    else:
        raise UnsupportedSyntax('BatchNorm backward LLVM: unsupported reduction length ' + str(length))
    for input_name in ('grad_out.coerce', 'x.coerce'):
        count = sum(root(x['operands'][0]) == input_name for x in loads)
        _need(count == expected_loads,
              input_name + ' input-load site count does not match the closed source-loop lowering')
    codec = 'llvm.convert.to.fp16.f32' if dtype == 'float16' else 'llvm.mxc.cvt.f32tobf16'
    collective_ids = tuple({item['id'] for item in group} for group in collective['calls'])
    output_items = []
    for store in by_root['grad_x.coerce']:
        value = closure(store['operands'][0])
        callees = {callee for item in value for callee in item['callees']}
        opcodes = {item['opcode'] for item in value}
        value_ids = {item['id'] for item in value}
        roots = {root(item['operands'][0]) for item in value
                 if item['opcode'] == 'load' and item['operands']}
        _need(codec in callees and {'fsub', 'fmul'} <= opcodes and
              {'grad_out.coerce', 'x.coerce', 'mean.coerce', 'rstd.coerce', 'weight.coerce'} <= roots,
              'grad_x output SSA slice lacks the typed backward formula/storage conversion')
        _need(all(group <= value_ids for group in collective_ids),
              'grad_x SSA output is not data-dependent on both distinct collective reductions')
        output_items.append(store['id'])
    for name in ('grad_bias.coerce', 'grad_weight.coerce'):
        value = closure(by_root[name][0]['operands'][0])
        callees = {callee for item in value for callee in item['callees']}
        _need({'llvm.mxc.bsm.bpermute', 'llvm.mxc.update.shfl.i32'} <= callees and
              any(item['opcode'] == 'fadd' for item in value),
              name + ' output SSA slice lacks its FP32 collective sum')
    return {'function': fn, 'collectives': collective,
            'stores': {k: tuple(x['id'] for x in v) for k, v in by_root.items()},
            'grad_x_sites': tuple(output_items),
            'source_loop_lowering': 'L8192 retains two serial CFG loops; L4096 expands the reduction recurrence and retains output CFG',
            'scope': 'SSA closure ties all public inputs to three output stores; source carry and output loop mapping checked'}
