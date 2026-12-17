"""Explicit domain-specialized construction; original execution IR is retained.

The internal billing view is not a replacement compiler execution IR. Default
build() remains unchanged. No evidence files, timings or old results are read.
"""
import ast
import json
import re
from dataclasses import dataclass, replace
from ..execution_ir.input_domains import prove, digest, ir_digest, RULE
from ..execution_ir.validation import validate_ir


@dataclass(frozen=True)
class DomainBuildResult:
    built: object
    billing_ir: object
    contract: object
    proof: object
    receipt: object


def _width(instruction):
    m = re.search(r'<(\d+) x ', instruction.representation_type)
    return int(m[1]) if m else 1


def billing_view(ir, contract):
    validate_ir(ir)
    proof = prove(ir, contract)
    records = {i.source.locator: i for f in ir.native_functions for i in f.instructions}
    dead = set(proof['excluded_native_lines'])
    updates = {}; removed = set(); ownership = []
    for n in ir.nodes:
        if not n.primitive_work:
            continue
        works = []
        for w in n.primitive_work:
            if sum(_width(records[r.locator]) for r in w.source_instructions) != w.numerator:
                raise ValueError('native width/count differs from original work')
            refs = tuple(r for r in w.source_instructions if r.locator not in dead)
            for r in w.source_instructions:
                ownership.append({'node': n.id, 'line': r.locator,
                                  'disposition': 'domain_unreachable' if r.locator in dead else 'charged'})
            if refs:
                works.append(replace(w, source_instructions=refs,
                                     numerator=sum(_width(records[r.locator]) for r in refs)))
        if not works:
            if n.kind not in {'math', 'macro'} or n.children:
                raise ValueError('cannot elide side effects or a structural owner')
            removed.add(n.id)
        else:
            support = n.native_support; work = n.work
            if support:
                refs = sorted((r for w in works for r in w.source_instructions), key=lambda r: int(r.locator))
                support = replace(support, instruction_ids=tuple(records[r.locator].id for r in refs), nominal_work=len(refs))
                work = replace(work, source_sites=len(refs))
            updates[n.id] = replace(n, primitive_work=tuple(works), native_support=support, work=work)
    # A numeric While can disappear only when its entire charged body and its
    # original native loop headers are unreachable. Memory and Sync never fold.
    nodes = {n.id: n for n in ir.nodes}
    loop_headers = {}
    for a in ir.alignments:
        try:
            data = json.loads(a.proof)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict) and 'native_lane_bindings' in data:
            for ident in a.nodes:
                if ident in nodes and nodes[ident].kind == 'while':
                    loop_headers[ident] = [b['native_header'] for b in data['native_lane_bindings']]
    deadblocks = set(proof['unreachable_blocks'])
    for n in ir.nodes:
        if n.kind != 'while':
            continue
        todo = list(n.children); descendants = set()
        while todo:
            key = todo.pop(); descendants.add(key); todo.extend(nodes[key].children)
        executable = {key for key in descendants if nodes[key].kind not in {'phi', 'sequence'}}
        if executable and executable <= removed:
            headers = loop_headers.get(n.id, [])
            if not headers or not set(headers) <= deadblocks:
                raise ValueError('empty billing loop lacks unreachable native-header proof')
            if any(nodes[key].kind not in {'phi', 'sequence', 'math', 'macro'} for key in descendants):
                raise ValueError('domain loop contains unaccounted side effects')
            removed.update(descendants | {n.id})
    kept = tuple(replace(updates.get(n.id, n), children=tuple(c for c in n.children if c not in removed))
                 for n in ir.nodes if n.id not in removed)
    for n in kept:
        if n.kind in {'for', 'while', 'vector', 'parallel'} and not n.children:
            raise ValueError('unexpected empty structural region')
    alignments = tuple(replace(a, nodes=tuple(x for x in a.nodes if x not in removed))
                       for a in ir.alignments if any(x not in removed for x in a.nodes))
    coverage = tuple(replace(c, expanded=tuple(x for x in c.expanded if x not in removed))
                     for c in ir.coverage if c.macro not in removed)
    view = replace(ir, nodes=kept, dependencies=tuple(d for d in ir.dependencies
                   if d.source not in removed and d.target not in removed and d.loop not in removed),
                   alignments=alignments, coverage=coverage)
    validate_ir(view)
    receipt = {'schema': 'ts-c500.domain-billing-view/1', 'rule': RULE,
               'full_execution_ir_sha256': ir_digest(ir), 'billing_view_sha256': ir_digest(view),
               'input_domain_sha256': digest(contract), 'removed_billing_nodes': sorted(removed),
               'native_source_dispositions': ownership,
               'applied': any(v['disposition'] == 'domain_unreachable' for v in ownership),
               'full_native_CFG_and_source_IR_retained': True,
               'scope': 'explicit internal billing projection; not a rewritten execution IR or final ISA'}
    return view, proof, receipt


def build_domain_program(ir, config, contract=None):
    from .api import build
    if contract is None:
        return DomainBuildResult(build(ir, config), ir, None, None, {'applied': False, 'reason': 'no domain; default conservative construction'})
    view, proof, receipt = billing_view(ir, contract)
    result = build(view, config)
    if receipt['applied']:
        # Add only literal provenance, never alter any cost or execution field.
        tree = ast.parse(result.export_source)
        matches = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Name) and n.func.id == 'KernelBuilder']
        if len(matches) != 1:
            raise ValueError('expected one explicit official KernelBuilder')
        keyword = next(v for v in matches[0].keywords if v.arg == 'metadata')
        metadata = ast.literal_eval(keyword.value)
        metadata['input_domain_contract_sha256'] = digest(contract)
        metadata['input_domain_contract_json'] = json.dumps(contract, sort_keys=True, separators=(',', ':'))
        keyword.value = ast.parse(repr(metadata), mode='eval').body
        source = ast.unparse(ast.fix_missing_locations(tree)) + '\n'
        namespace = {'__name__': 'domain_official_builder_export'}
        exec(compile(source, '<domain official builder>', 'exec'), namespace)
        result = replace(result, program=namespace['build_program'](), export_source=source)
    return DomainBuildResult(result, view, contract, proof, receipt)
