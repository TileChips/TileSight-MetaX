"""Closed native-cost coverage contract, independent of frontend and Builder.

Expanded math is the value semantics. A macro owns only native cost, has no
numerical side effects, and occupies one explicit serial invocation. Coverage
is never inferred from an operator name or zero work. This is not a proof that
the compiler facts correspond to this IR; evidence audit must establish that.
"""
from .schema import Expr,Unknown

RULE = 'native.group_demands/1'
ROLE = 'native_cost_only_expanded_value_semantics'

def groups(ir):
    nodes={n.id:n for n in ir.nodes};parents={c:n.id for n in ir.nodes for c in n.children}
    result={};inactive={};domains={d.id:d for d in ir.domains}
    def chain(n):
        out=[];key=parents.get(n.id)
        while key:
            owner=nodes[key]
            if owner.kind in {'for','while'}:out.append(key)
            key=parents.get(key)
        return tuple(reversed(out))
    def zero(e):return isinstance(e,Expr) and e.op=='const' and type(e.value) in (int,float) and e.value==0
    for c in ir.coverage:
        owner=nodes.get(c.macro)
        if c.rule_id!=RULE and not (owner and owner.semantic_role==ROLE):continue
        if c.rule_id!=RULE or c.charging!='macro' or not owner or owner.kind!='macro' or owner.semantic_role!=ROLE:
            raise ValueError('native group requires exact rule, role and macro charging')
        if not c.expanded or len(set(c.expanded))!=len(c.expanded) or c.macro in c.expanded or owner.children:
            raise ValueError('native group must name unique expanded math leaves')
        if owner.expression or owner.destination_address or owner.matrix or owner.native_support or owner.sync or owner.condition or owner.address or owner.inputs or owner.outputs:
            raise ValueError('native cost owner cannot add numerical/control side effects')
        if not owner.primitive_work or not owner.work or not isinstance(owner.work.billed_amount,Expr) or owner.work.billed_amount.op!='const' or owner.work.billed_amount.value<=0:
            raise ValueError('native group needs known positive unique cost')
        if tuple(d for d in owner.work.domains if domains[d].kind=='serial')!=tuple(nodes[x].domain for x in chain(owner)):raise ValueError('native cost owner replays a source serial domain')
        if owner.work.unit!='scalar_evaluations' or owner.work.billing_unit!='native_lane_equivalents':raise ValueError('native group unit mismatch')
        if c.macro in result or c.macro in inactive:raise ValueError('overlapping native group owner')
        members=[]
        for ident in c.expanded:
            n=nodes.get(ident)
            if not n or n.kind!='math' or n.children or n.primitive_work or not n.expression or not n.destination_address or not n.work:
                raise ValueError('native group expanded member must retain explicit math store')
            if not zero(n.work.billed_amount) or n.work.conversion_rule!=RULE or n.work.billing_unit!='included_native_group':
                raise ValueError('expanded math requires explicit inclusion, never unknown/default zero')
            if tuple(d for d in n.work.domains if domains[d].kind!='serial')!=tuple(d for d in owner.work.domains if domains[d].kind!='serial') or n.work.incorporated_domains!=owner.work.incorporated_domains:
                raise ValueError('native group mixes participating/vector domains')
            if tuple(d for d in n.work.domains if domains[d].kind=='serial')!=tuple(nodes[x].domain for x in chain(n)):raise ValueError('expanded source work serial domains differ from true enclosing Loop')
            if ident in inactive or ident in result:raise ValueError('native group overlapping cost ownership')
            inactive[ident]=c.macro;members.append(n)
        rs=set(b for n in members for b in n.buffer_reads);ws=set(b for n in members for b in n.buffer_writes)
        if set(owner.buffer_reads)!=rs or set(owner.buffer_writes)!=ws or len(owner.buffer_reads)!=len(rs) or len(owner.buffer_writes)!=len(ws):raise ValueError('native group actual read/write union differs')
        # End-of-region billing can cover a fully unrolled fixed source loop.
        # Its true numerical math remains in that loop; native work is charged
        # once after it, never multiplied by source trips a second time.
        parent=parents.get(owner.id)
        if not parent or nodes[parent].kind not in {'vector','sequence'} or nodes[parent].children[-1]!=owner.id:raise ValueError('native group must end its explicit value region')
        found=[]
        def region(ident):
            n=nodes[ident]
            if ident==owner.id:return
            if n.kind=='math':found.append(ident);return
            if n.kind in {'read','write','phi'}:return
            if n.kind not in {'sequence','for'}:raise ValueError('native group crosses unsupported control/synchronization')
            if n.kind=='for':
                d=next((d for d in ir.domains if d.id==n.domain),None)
                if not d or not isinstance(d.extent,Expr) or d.extent.op!='const' or type(d.extent.value)!=int or d.extent.value<=0:raise ValueError('native group requires known positive fixed source loop')
            for child in n.children:region(child)
        for child in nodes[parent].children:region(child)
        if set(found)!=set(c.expanded):raise ValueError('native group must cover complete value region math exactly')
        if any(chain(n)[:len(chain(owner))]!=chain(owner) for n in members):raise ValueError('native group crosses enclosing serial invocation')
        refs=[(r.artifact_id,r.sha256,r.locator) for w in owner.primitive_work for r in w.source_instructions]
        if len(set(refs))!=len(refs):raise ValueError('native group duplicates primitive source instruction')
        if any(w.engine not in {'cuda','sfu'} for w in owner.primitive_work):raise ValueError('native group scalar/SFU work only; no hidden matrix macro')
        result[c.macro]=c
    for n in ir.nodes:
        if n.semantic_role==ROLE and n.id not in result:raise ValueError('native cost-only macro lacks coverage')
        if n.work and (n.work.conversion_rule==RULE or n.work.billing_unit=='included_native_group') and n.id not in inactive and n.id not in result:raise ValueError('unowned included native math')
    if result:
        refs=[(r.artifact_id,r.sha256,r.locator) for n in ir.nodes for w in n.primitive_work for r in w.source_instructions]
        if len(set(refs))!=len(refs):raise ValueError('primitive source instruction charged by multiple owners')
    return result,inactive
