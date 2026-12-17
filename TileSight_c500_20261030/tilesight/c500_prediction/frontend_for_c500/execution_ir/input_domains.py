"""Small, fail-closed proof kernel for an explicitly supplied input domain.

This module reads no files, prices no work and changes no execution IR.  It
tracks only input bit slices, exact promotions and fabs. Unknown arithmetic,
phi values and quadrant conditions deliberately remain unknown.
"""
import hashlib
import json
import math
import re
import struct
from .schema import encode

SCHEMA = 'ts-c500.input-domain/1'
RULE = 'input_domain.unreachable_native/1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def ir_digest(ir):
    return digest(encode(ir))


def constant(text):
    if text.startswith('0x'):
        return struct.unpack('>d', bytes.fromhex(text[2:]))[0]
    return float(text)


def check_contract(ir, contract):
    if contract.get('schema') != SCHEMA or contract.get('rule') != RULE:
        raise ValueError('unregistered input-domain contract')
    if contract.get('execution_ir_sha256') != ir_digest(ir):
        raise ValueError('input-domain contract belongs to another full IR')
    if len(ir.stages) != 1 or len(ir.native_functions) != 1:
        raise ValueError('input-domain proof supports one admitted native core')
    fn = ir.native_functions[0]
    if fn.symbol != ir.stages[0].symbol:
        raise ValueError('native core identity differs')
    pins = contract.get('source_pins', {})
    if not {'llvm', 'inputs', 'frozen_source', 'compile_input', 'host'} <= set(pins):
        raise ValueError('input domain lacks source pins')
    if any(not re.fullmatch('[0-9a-f]{64}', x) for x in pins.values()):
        raise ValueError('invalid input-domain source hash')
    # device_sha256 is the parsed kernel-body identity, not the whole C++
    # translation unit. Keep both identities rather than conflating hashes.
    compile_pins = {s.sha256 for s in ir.stages[0].sources if s.artifact_id == 'compile_input'}
    if compile_pins != {pins['compile_input']} or pins['host'] != ir.stages[0].host_sha256:
        raise ValueError('input domain changes the compiled implementation')
    if any(i.source.sha256 != pins['llvm'] for i in fn.instructions):
        raise ValueError('input-domain LLVM identity differs')
    buffers = {b.id: b for b in ir.buffers}
    bindings = {b.position: b for b in ir.stages[0].bindings}
    ranges = {}
    for item in contract.get('ranges', []):
        pos = item['parameter_position']
        if type(pos) is not int or pos not in bindings or pos >= len(fn.parameters) or pos in ranges:
            raise ValueError('ambiguous input-domain ABI position')
        b = buffers[bindings[pos].actual]
        public = buffers.get(b.alias_of)
        if (b.identity != 'kernel_view' or b.storage_dtype not in {'fp16', 'bf16'} or
                public is None or public.identity != 'public_input' or
                b.byte_offset is None or b.byte_offset.op != 'const' or b.byte_offset.value != 0 or
                item['kernel_buffer'] != b.id or item['public_buffer'] != public.id or
                item['dtype'] != b.storage_dtype):
            raise ValueError('input-domain public/kernel view not proved')
        lo, hi = item['lower'], item['upper']
        if (type(lo) not in (int, float) or type(hi) not in (int, float) or
                not math.isfinite(lo) or not math.isfinite(hi) or lo > hi or
                item.get('finite') is not True):
            raise ValueError('input-domain interval must be finite and ordered')
        # This version accepts exact endpoints only, never rounds inward.
        for endpoint in (lo, hi):
            if b.storage_dtype == 'fp16':
                try:
                    rounded = struct.unpack('>e', struct.pack('>e', endpoint))[0]
                except OverflowError as error:
                    raise ValueError('FP16 endpoint exceeds finite storage range') from error
                if rounded != endpoint:
                    raise ValueError('FP16 endpoint needs outward rounding proof')
            elif struct.unpack('>I', struct.pack('>f', endpoint))[0] & 65535:
                raise ValueError('BF16 endpoint needs outward rounding proof')
        ranges[pos] = item
    if not ranges:
        raise ValueError('no explicit admitted input domain')
    return ranges


def prove(ir, contract):
    ranges = check_contract(ir, contract)
    fn = ir.native_functions[0]
    values = {fn.parameters[pos]: ('ptr', pos) for pos in ranges}
    trace = {}

    def bits(width, item, pos):
        # Each loaded storage value contributes its own exact IEEE bit slice.
        return ('bits', tuple((pos, k // 16, item['dtype'], item['lower'], item['upper'], k % 16)
                              for k in range(width)))

    def float_from_bits(value, width):
        if not value or value[0] != 'bits':
            return None
        a = value[1]
        if len(a) != width:
            return None
        if width == 16 and all(isinstance(x, tuple) for x in a):
            x = a[0]
            if all(v[:5] == x[:5] and v[5] == j for j, v in enumerate(a)):
                return ('float', x[3], x[4], False)
        if width == 32 and all(v == 0 for v in a[:16]) and all(isinstance(x, tuple) for x in a[16:]):
            x = a[16]
            if x[2] == 'bf16' and all(v[:5] == x[:5] and v[5] == j for j, v in enumerate(a[16:])):
                return ('float', x[3], x[4], False)
        return None

    def sign(value):
        if not value or value[0] != 'bits':
            return None
        top = value[1][-1]
        if isinstance(top, tuple) and top[5] == 15:
            if top[3] > 0:
                return False
            if top[4] < 0:
                return True
        return None

    gates = []
    for ins in fn.instructions:
        text = ins.expression_syntax
        rhs = text.split(' = ', 1)[-1]
        args = [values.get(x) for x in ins.operands]
        value = None
        if ins.opcode == 'getelementptr' and args and args[0] and args[0][0] == 'ptr':
            value = args[0]
        elif ins.opcode == 'load' and args and args[0] and args[0][0] == 'ptr':
            m = re.match(r'load i(16|32|64),', rhs)
            if m:
                pos = args[0][1]
                value = bits(int(m[1]), ranges[pos], pos)
        elif ins.opcode in {'lshr', 'shl', 'and', 'trunc', 'zext'} and args and args[0] and args[0][0] == 'bits':
            a = args[0][1]
            if ins.opcode in {'trunc', 'zext'}:
                m = re.search(r' to i(16|32|64)$', rhs)
                if m:
                    width = int(m[1])
                    value = ('bits', a[:width] if ins.opcode == 'trunc' else a + (0,) * (width - len(a)))
            else:
                m = re.search(r', (-?\d+)$', rhs)
                if m:
                    k = int(m[1]); w = len(a)
                    if ins.opcode in {'lshr', 'shl'} and 0 <= k < w:
                        value = ('bits', a[k:] + (0,) * k if ins.opcode == 'lshr' else (0,) * k + a[:w-k])
                    elif ins.opcode == 'and':
                        value = ('bits', tuple(v if (k >> j) & 1 else 0 for j, v in enumerate(a)))
        elif ins.opcode == 'bitcast' and args and args[0]:
            if rhs.endswith(' to float'):
                value = float_from_bits(args[0], 32)
            elif args[0][0] == 'float' and rhs.endswith(' to i32'):
                lo, hi = args[0][1:3]
                # Only the sign bit can be proved; no other bits are invented.
                token = ('fp32', lo, hi)
                value = ('float_bits', token)
        elif ins.opcode == 'call' and ins.callees:
            if ins.callees[0] == 'llvm.convert.from.fp16.f32' and args:
                value = float_from_bits(args[0], 16)
            elif ins.callees[0] == 'llvm.fabs.f32' and args and args[0] and args[0][0] == 'float':
                lo, hi = args[0][1:3]
                value = ('float', 0 if lo <= 0 <= hi else min(abs(lo), abs(hi)), max(abs(lo), abs(hi)), True)
        elif ins.opcode == 'icmp' and re.search(r'icmp slt i(?:32|64) %[^,]+, 0$', rhs) and args:
            arg = args[0]
            outcome = sign(arg)
            if arg and arg[0] == 'float_bits':
                lo, hi = arg[1][1:3]
                outcome = False if lo > 0 else True if hi < 0 else None
            if outcome is not None:
                value = ('bool', outcome)
        elif ins.opcode == 'fcmp' and args and args[0] and args[0][0] == 'float' and args[0][3]:
            m = re.search(r'ogt float %[^,]+, (0x[0-9A-Fa-f]{16}|[-+0-9.eE]+)$', rhs)
            if m:
                threshold = constant(m[1]); lo, hi = args[0][1:3]
                outcome = False if hi <= threshold else True if lo > threshold else None
                if outcome is not None:
                    value = ('bool', outcome)
        if value is not None and ins.result:
            values[ins.result] = value
            trace[ins.result] = {'line': ins.source.locator, 'syntax': text,
                                 'parents': tuple(x for x in ins.operands if x in values)}
        if ins.opcode == 'br' and len(ins.successors) == 2:
            condition = next((x for x in ins.operands if values.get(x, (None,))[0] == 'bool'), None)
            if condition is not None:
                truth = values[condition][1]
                gates.append({'condition': condition, 'condition_line': next(i.source.locator for i in fn.instructions if i.result == condition),
                              'branch_line': ins.source.locator, 'block': ins.block,
                              'condition_value': truth, 'successor': ins.successors[0 if truth else 1]})
    # Rebuild reachability; no instruction is erased merely for feeding a dead
    # user. Hoisted input conversions and constants in entry remain reachable.
    edges = {b: set() for b in fn.blocks}; override = {g['branch_line']: g['successor'] for g in gates}
    for ins in fn.instructions:
        edges[ins.block].update((override[ins.source.locator],) if ins.source.locator in override else ins.successors)
    visited = set(); pending = [fn.blocks[0]]
    while pending:
        block = pending.pop()
        if block not in visited:
            visited.add(block); pending.extend(edges[block] - visited)
    dead = set(fn.blocks) - visited
    excluded = sorted((i.source.locator for i in fn.instructions if i.block in dead), key=int)
    return {'gates': gates, 'unreachable_blocks': sorted(dead), 'excluded_native_lines': excluded,
            'traces': trace, 'scope': 'input-domain reachability only; full IR and unresolved lane/warp paths retained'}
