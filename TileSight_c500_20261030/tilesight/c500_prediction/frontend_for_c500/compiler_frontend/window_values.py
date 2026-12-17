"""Independent full C address closure and finite raw TIR/C/LLVM values."""
import math,copy
from .direct_space import source_envelope,c_address,walk,substitute,DT
from .direct_address import *
from .direct_machine import MapCParser,MapCValues,LazyCells
from .direct_llvm_machine import LLVMMapValues
from .value_machine import cast,Ptr,size
from .native_value_audit import PROBES,equal_value
from .window_source import require

class WindowCValues(MapCValues):
    def expr(self,n):
        if n==('name','MACART_INF_F'):return cast(math.inf,'float')
        if n==('name','MACART_NAN_F'):return cast(math.nan,'float')
        return super().expr(n)

def constants(by):
    text=by['tl_common_header'].payload
    require('#define MACART_INF_F __int_as_float(0x7f800000)' in text and '#define MACART_NAN_F __int_as_float(0x7fffffff)' in text,'header constant macro definition differs')
    return {'artifact':by['tl_common_header'].id,'sha256':by['tl_common_header'].receipt.sha256,'meaning':'IEEE fp32 +Inf and quiet NaN bitcast, NaN payload not compared','historical_exact_header':'not proved; source/native constants and actual value paths independently cross-checked'}

def c_maps(by,t,m,maps):
    constants(by);source_envelope(by['compile_input'].payload,t,m);tree=MapCParser(by['compile_input'].payload,m['symbol']).tree
    def unroll(n,env):
        if not isinstance(n,tuple) or not n:return n
        if n[0]=='name' and n[1] in env:return ('constant','i32',env[n[1]])
        if n[0]=='for':
            _,key,a,b,body=n;require(a==('constant','i32',0) and b[0:2]==('constant','i32') and b[2] in {maps['lanes'],maps['window']},'window C loop extent not declared lane/window')
            require(key not in env and 1<=b[2]<=32,'window C lexical loop scope')
            return ('block',tuple(unroll(body,{**env,key:i}) for i in range(b[2])))
        return tuple(unroll(x,env) if isinstance(x,tuple) else x for x in n)
    expanded=unroll(tree,{});pub={k:b for k,b in t['buffers'].items() if b['scope']=='global'};logical=maps['loads']+[maps['output']];sites=[];approved=set();covered=set()
    def memory(n,kind,conditional):
        if not isinstance(n,tuple) or not n:return
        if n[0]=='index' and n[1][0]=='name' and n[1][1] in pub:
            require(not conditional,'window conditional global traffic requires another active-domain rule');root=n[1][1];q=c_address(n[2],maps['domain']);matches=[]
            for j,(r,target) in enumerate(logical):
                if root!=r or (kind=='store')!=(j==len(logical)-1):continue
                for lane in range(maps['lanes']):
                    try:proof=prove_equal(q,substitute(target,'lane',lane),maps['domain']);matches.append((j,lane,proof))
                    except Gap:pass
            require(len(matches)==1,'window actual C public memory association absent/ambiguous');j,lane,proof=matches[0];require((j,lane) not in covered,'window duplicate C public issued scalar word');covered.add((j,lane));approved.update(id(x) for _,x in walk(n[2]));sites.append({'kind':kind,'root':root,'logical_window_word':j,'lane':lane,'proof':proof});return
        for x in n:
            if isinstance(x,tuple):memory(x,kind,conditional)
    def stmt(n,conditional=False):
        if n[0]=='block':
            for x in n[1]:stmt(x,conditional)
        elif n[0]=='assign':memory(n[1],'store',conditional);memory(n[2],'load',conditional)
        elif n[0]=='decl':
            require(n[3] is None,'window C private array needs another lifetime contract')
            if n[4] is not None:memory(n[4],'load',conditional)
        elif n[0]=='if':memory(n[1],'load',conditional);stmt(n[2],True);stmt(n[3],True)
        else:raise Gap('window C statement outside closed grammar '+n[0])
    stmt(expanded)
    require(covered=={(j,l) for j in range(len(logical)) for l in range(maps['lanes'])},'C scalar input/output word inventory incomplete')
    for path,n in walk(expanded):
        if n and n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')):require(id(n) in approved,'C spatial coordinate affects value/control rather than proved address')
    return tree,{'status':'pass','sites':sites,'scope':'fixed C loops statically expanded for complete issued scalar traffic and all coordinate uses; no source execution'}

_CACHE={}
def cross_values(by,t,m,ll,maps,native):
    key=tuple(by[k].receipt.sha256 for k in ('tir','compile_input','llvm','actual_config','wrapper_window_kernel','tl_common_header'))
    if key in _CACHE:return copy.deepcopy(_CACHE[key])
    tree,cproof=c_maps(by,t,m,maps);L=maps['lanes'];out=maps['out'];input_=maps['input'];unit=size(DT[t['buffers'][out]['dtype']]);checks=0;coords={'threadIdx.x':0,'blockIdx.x':0,'blockIdx.y':0}
    # Added NaN/Inf independently exercise max/NaN state and final selection.
    probes=tuple(PROBES)+(math.nan,math.inf,-math.inf)
    def factory(probe):return lambda i:probes[(probe+3*(i^(i>>7)^(i>>13)))%len(probes)]
    for probe in range(len(probes)):
        f=factory(probe);public=[(root,DT[t['buffers'][root]['dtype']],[]) for root in m['parameters']];cm=WindowCValues(tree,m['parameters'],public,coordinates=coords);lm=LLVMMapValues(ll['reachable'][0],public,coordinates=coords,proved_address_ids=native['proved_address_SSA'])
        expected_positions=[]
        for lane in range(L):expected_positions.append(value(substitute(maps['output'][1],'lane',lane),{'bx':0,'tx':0,'by':0}))
        want_bytes={i*unit+b for i in expected_positions for b in range(unit)}
        for machine in (cm,lm):
            for root in m['parameters']:machine.mem.roots[root]=LazyCells(math.prod(t['buffers'][root]['shape']),DT[t['buffers'][root]['dtype']],f if root==input_ else None,root==input_)
            machine.run();written={start+j for root,start,n in machine.mem.writes if root==out for j in range(n)};require(written==want_bytes,'raw C/LLVM output spatial byte window differs')
        for lane,pos in enumerate(expected_positions):
            values=[cast(f(value(substitute(q,'lane',lane),{'bx':0,'tx':0,'by':0})),DT[t['buffers'][input_]['dtype']]).data for root,q in maps['loads']];ref=cast(math.nan if any(math.isnan(x) for x in values) else max([-math.inf]+values),DT[t['buffers'][out]['dtype']]).data
            for machine in (cm,lm):require(equal_value(ref,machine.mem.load(Ptr(out,pos*unit,DT[t['buffers'][out]['dtype']])).data),'independent fixed-window/TIR/C/LLVM values disagree')
            checks+=1
    result={'status':'pass','checks':checks,'probes':len(probes),'C_spatial':cproof,'header_constants':constants(by),'limits':'finite synthetic data after complete spatial/address closure; ideal helper rounding, no all-input/device FTZ/NaN payload/final ISA or physical timing proof'};_CACHE[key]=result;return copy.deepcopy(result)
