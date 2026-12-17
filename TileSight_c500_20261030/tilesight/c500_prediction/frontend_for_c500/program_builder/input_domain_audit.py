"""Independent two-ledger audit of original IR and actual domain Program.

Never imports the constructor or calls its billing-view transformation.
"""
import json
import re
from dataclasses import fields, replace
from ..execution_ir.input_domains import prove, digest, ir_digest
from ..execution_ir.validation import validate_ir
from .independent_audit import audit


def audit_domain_program(ir, result):
    errors = []
    try:
        validate_ir(ir)
        view = result.billing_ir
        validate_ir(view)
        if result.contract is None:
            if ir != view:
                raise ValueError('no-domain path changed the execution IR')
            underlying = audit(ir, result.built)
            return {'status': underlying.status, 'official_program_audit': underlying,
                    'original_ir_and_billing_ledger_checked': True, 'domain_applied': False}
        proof = prove(ir, result.contract)
        if proof != result.proof or ir_digest(ir) != result.receipt['full_execution_ir_sha256'] or ir_digest(view) != result.receipt['billing_view_sha256']:
            raise ValueError('domain proof or original/billing IR digest differs')
        dead = set(proof['excluded_native_lines']); nodes = {n.id: n for n in ir.nodes}
        projected = {n.id: n for n in view.nodes}; removed = set(nodes) - set(projected)
        if not set(projected) <= set(nodes) or sorted(removed) != result.receipt['removed_billing_nodes']:
            raise ValueError('domain billing added/unaccounted nodes')
        native = {i.source.locator: i for f in ir.native_functions for i in f.instructions}
        def expected_works(n):
            out = []
            for w in n.primitive_work:
                refs = tuple(r for r in w.source_instructions if r.locator not in dead)
                count = sum(int(re.search(r'<(\d+) x ', native[r.locator].representation_type)[1])
                            if '<' in native[r.locator].representation_type else 1 for r in refs)
                if refs:
                    out.append(replace(w, source_instructions=refs, numerator=count))
            return tuple(out)
        for ident, old in nodes.items():
            if ident in removed:
                if old.primitive_work:
                    if expected_works(old) or old.kind not in {'math', 'macro'} or old.children:
                        raise ValueError('removed reachable work or side effect')
                elif old.kind not in {'phi', 'sequence', 'while'}:
                    raise ValueError('removed memory/sync/unsupported structure')
                continue
            now = projected[ident]
            expected = expected_works(old)
            support = old.native_support; work = old.work
            if support and old.primitive_work:
                ids = [native[r.locator].id for w in expected for r in w.source_instructions]
                if set(now.native_support.instruction_ids) != set(ids) or now.native_support.nominal_work != len(ids):
                    raise ValueError('qualified native support did not partition source ownership')
                support = replace(support, instruction_ids=now.native_support.instruction_ids, nominal_work=len(ids))
                work = replace(work, source_sites=len(ids))
            allowed = replace(old, children=tuple(c for c in old.children if c not in removed),
                              primitive_work=expected, native_support=support, work=work)
            if now != allowed:
                raise ValueError('billing view changed something other than proved native work: ' + ident)
        # All removed nonwork nodes must belong to a fully removed native While
        # whose independently retained header blocks are unreachable.
        accounted = set()
        for ident in removed:
            old = nodes[ident]
            if old.kind != 'while':
                continue
            descendants = set(); pending = list(old.children)
            while pending:
                child = pending.pop(); descendants.add(child); pending.extend(nodes[child].children)
            if not descendants <= removed:
                raise ValueError('only part of a serial region was discarded')
            headers = []
            for a in ir.alignments:
                try:
                    data = json.loads(a.proof)
                except (ValueError, TypeError):
                    continue
                if ident in a.nodes and isinstance(data, dict):
                    headers.extend(v['native_header'] for v in data.get('native_lane_bindings', []))
            if not headers or not set(headers) <= set(proof['unreachable_blocks']):
                raise ValueError('removed serial region still has reachable native control')
            accounted.update(descendants | {ident})
        if any(not nodes[x].primitive_work and x not in accounted for x in removed):
            raise ValueError('unexplained structural node omission')
        expected_deps = tuple(d for d in ir.dependencies if d.source not in removed and d.target not in removed and d.loop not in removed)
        if view.dependencies != expected_deps:
            raise ValueError('domain changed a surviving dependence/carry')
        for f in fields(ir):
            if f.name not in {'nodes', 'dependencies', 'alignments', 'coverage'} and getattr(ir, f.name) != getattr(view, f.name):
                raise ValueError('domain changed original launch/resources/SSA/buffers: ' + f.name)
        expected_align = tuple(replace(a, nodes=tuple(x for x in a.nodes if x not in removed)) for a in ir.alignments if any(x not in removed for x in a.nodes))
        expected_cov = tuple(replace(c, expanded=tuple(x for x in c.expanded if x not in removed)) for c in ir.coverage if c.macro not in removed)
        if view.alignments != expected_align or view.coverage != expected_cov:
            raise ValueError('domain changed noncharging source coverage beyond its explicit node projection')
        expected_ledger = [{'node': n.id, 'line': r.locator, 'disposition': 'domain_unreachable' if r.locator in dead else 'charged'}
                           for n in ir.nodes for w in n.primitive_work for r in w.source_instructions]
        if result.receipt['native_source_dispositions'] != expected_ledger:
            raise ValueError('full native-fact ledger differs from billed/excluded partition')
        applied = any(v['disposition'] == 'domain_unreachable' for v in expected_ledger)
        metadata = dict(result.built.program.launches[0].metadata)
        if applied and (metadata.get('input_domain_contract_sha256') != digest(result.contract) or
                        metadata.get('input_domain_contract_json') != json.dumps(result.contract, sort_keys=True, separators=(',', ':'))):
            raise ValueError('actual Program lacks the explicit input-domain guard/provenance')
        underlying = audit(view, result.built)
        if underlying.status != 'pass':
            raise ValueError('official actual-field audit failed: ' + str(underlying.diagnostics))
        return {'status': 'pass', 'domain_applied': applied, 'full_native_fact_ledger': 'pass',
                'domain_billing_ledger': 'pass', 'original_ir_and_billing_ledger_checked': True,
                'official_program_audit': underlying, 'removed_billing_nodes': sorted(removed)}
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        errors.append(str(error))
    return {'status': 'failed', 'errors': errors}
