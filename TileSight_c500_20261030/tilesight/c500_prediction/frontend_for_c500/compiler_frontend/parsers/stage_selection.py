"""Joint core/stage association, still requiring downstream semantic audit.

Selects an actual C definition, host packed call, matching TIR launch region,
ABI pointer roots, and reachable LLVM graph from the same admitted bundle.
It never promotes a textual association to mathematical equivalence.
"""
import ast
from dataclasses import dataclass
from .static import UnsupportedSyntax,llvm_module
from .launch_regions import tir_launch_regions,c_kernel_definitions,host_call_bindings
from .public_abi import bind_core

@dataclass(frozen=True)
class SelectedStage:
    symbol: str
    role: str
    ordinal: int
    grid: tuple[int,int,int]
    block: tuple[int,int,int]
    dynamic_shared_bytes: int
    tir_function: str
    tir_start_line: int
    tir_end_line: int
    C_start_line: int
    C_end_line: int
    host_call_line: int
    pointer_bindings: tuple
    ABI: dict
    native: dict
    source_hashes: tuple

@dataclass(frozen=True)
class StageSelection:
    schema: str
    core: SelectedStage
    stages: tuple[SelectedStage,...]
    scope: str


def select(bundle):
    if bundle.status!='ready':raise UnsupportedSyntax('stage selection: reader source set is blocked')
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts})
    definitions=c_kernel_definitions(by['compile_input'].payload)
    regions=tir_launch_regions(by['tir'].payload)
    config=by['actual_config'].payload;roles=config.get('compiled_activity_roles',[])
    records={v['symbol']:v for v in roles}
    if len(records)!=len(roles):raise UnsupportedSyntax('stage selection: duplicate actual activity symbol')
    if len(definitions)>1:
        cores=[r['symbol'] for r in roles if r.get('role')=='core']
        if len(cores)!=1 or set(records)!={d.symbol for d in definitions} or config.get('core_symbol')!=cores[0]:raise UnsupportedSyntax('stage selection: multikernel requires one jointly recorded core and complete activity roles')
        core_symbol=cores[0]
    else:
        core_symbol=definitions[0].symbol
        if config.get('core_symbol',core_symbol)!=core_symbol or roles and (set(records)!={core_symbol} or records[core_symbol].get('role')!='core'):raise UnsupportedSyntax('stage selection: single-kernel actual identity conflict')
    result=[];used=set()
    for definition in definitions:
        call=host_call_bindings(by['host'].payload,definition.symbol,definition.parameters)
        abi=bind_core(by['tir'].payload,by['host'].payload,call)
        dynamic='extern __shared__' in definition.source
        matches=[]
        for index,region in enumerate(regions):
            prefix=tuple(n for axis,n in region.block_axis_order)+region.block
            launch=call['launch_integers']
            if tuple(launch[:len(prefix)])!=prefix or len(launch)!=len(prefix)+int(dynamic):continue
            names={n.id for n in ast.walk(region.node) if isinstance(n,ast.Name)}
            if not all(b['host_actual'] in names or b['backing'] in names for b in abi['bindings']):continue
            matches.append((index,region))
        if len(matches)!=1:raise UnsupportedSyntax('stage selection: TIR/host launch and ABI region association is not unique for '+definition.symbol+'; matches='+str(len(matches)))
        index,region=matches[0]
        if index in used:raise UnsupportedSyntax('stage selection: two native stages claim one TIR launch region')
        used.add(index)
        if definition.threads!=region.block[0]*region.block[1]*region.block[2]:raise UnsupportedSyntax('stage selection: launch_bounds differs from actual TIR block')
        role='core' if definition.symbol==core_symbol else records[definition.symbol]['role']
        if definition.symbol in records:
            rec=records[definition.symbol]
            if rec['compiled_threads']!=definition.threads or rec['definition_line']!=definition.line:raise UnsupportedSyntax('stage selection: actual activity C location/thread conflict')
        native=llvm_module(by['llvm'].payload,definition.symbol)
        shared=call['launch_integers'][-1] if dynamic else 0
        if role=='core':
            r=config['resources']
            if region.grid!=tuple(r['grid_'+a] for a in 'xyz') or region.block!=tuple(r['block_'+a] for a in 'xyz') or shared!=r['dynamic_shared_memory_bytes']:raise UnsupportedSyntax('stage selection: selected core launch/resource conflict')
        hashes=tuple((by[k].id,by[k].receipt.sha256) for k in ('tir','compile_input','host','llvm','actual_config','binary'))
        result.append(SelectedStage(definition.symbol,role,index,region.grid,region.block,shared,region.function,region.start_line,region.end_line,definition.line,definition.end_line,call['call_line'],call['bindings'],abi,native,hashes))
    result.sort(key=lambda r:r.host_call_line)
    if [s.ordinal for s in result]!=sorted(s.ordinal for s in result) or len(used)!=len(regions):raise UnsupportedSyntax('stage selection: host/TIR launch order or complete stage coverage conflict')
    core=next(s for s in result if s.symbol==core_symbol)
    return StageSelection('ts-c500.stage-association/1',core,tuple(result),'joint syntax, launch, ABI data roots, and native graph association; downstream complete math/layout/metadata/control audit remains mandatory')
