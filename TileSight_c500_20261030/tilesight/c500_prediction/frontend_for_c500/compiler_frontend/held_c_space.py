"""Independent source C lane-loop/private-select contract, isolated from direct rule."""
from .direct_space import *
def held_c_maps(by,t,m,maps):
    source_envelope(by['compile_input'],t,m)
    tree=CParser(by['compile_input'],m['symbol']).tree;public={k:b for k,b in t['buffers'].items() if b['scope']=='global'};logical=maps['loads']+[maps['output']];approved=set();sites=[];covered={}
    def endpoint(n):
        if not n:return None
        if n[0]=='index' and n[1][0]=='name' and n[1][1] in public:
            root=n[1][1];q=c_address(n[2],maps['domain']);return root,q,size(DT[public[root]['dtype']]),n[2]
        if n[0:2]==('unary','*') and n[2][0]=='castptr':
            _,typ,p=n[2]
            if p[0]=='name':root=p[1];q=const(0);approved_node=p
            elif p[0:2]==('binary','+') and p[2][0]=='name':root=p[2][1];q=c_address(p[3],maps['domain']);approved_node=p[3]
            else:return None
            if root in public:return root,q,size(typ),approved_node
        return None
    def memory(n,kind):
        if not n:return
        p=endpoint(n)
        if p:
            root,q,width,index=p;unit=size(DT[public[root]['dtype']]);found=[]
            for ordinal,(r,source) in enumerate(logical):
                if r!=root or (kind=='store')!=(ordinal==len(logical)-1):continue
                count=maps['lanes'] if 'lane' in names(source) else 1
                for start in range(count):
                    if width%unit or start+width//unit>count:continue
                    try:proof=equal(scale(q,unit),scale(substitute(source,'lane',start),unit),maps['domain'])
                    except Gap:continue
                    found.append((ordinal,start,width//unit,proof))
            if len(found)!=1:raise Gap('C public root/address/width association absent/ambiguous '+repr(n))
            ordinal,start,count,proof=found[0];covered.setdefault(ordinal,set()).update(range(start,start+count));approved.update(id(node) for path,node in walk(index));sites.append({'kind':kind,'root':root,'Q_elements':q,'bytes':width,'logical_input_or_output':ordinal,'proof':proof});return
        if isinstance(n,tuple):
            for v in n:
                if isinstance(v,tuple):memory(v,kind)
    def stmt(n):
        if n[0]=='block':
            for child in n[1]:stmt(child)
        elif n[0]=='decl':
            if n[3] is not None:
                count=c_address(n[3],maps['domain'])
                if count[0]!='const' or not 1<=count[1]<=32:raise Gap('direct C dynamic array domain not admitted')
            if n[4] is not None:memory(n[4],'load')
        elif n[0]=='assign':memory(n[1],'store');memory(n[2],'load')
        elif n[0]=='for':
            a,b=c_address(n[2],maps['domain']),c_address(n[3],maps['domain'])
            if a!=const(0) or b!=const(maps['lanes']):raise Gap('held C loop is not the original explicit lane domain')
            previous=len(sites);stmt(n[4])
            if len(sites)!=previous:raise Gap('held C loop public traffic needs another issued-domain rule')
        elif n[0]=='if':
            previous=len(sites);memory(n[1],'load');stmt(n[2]);stmt(n[3])
            if len(sites)!=previous:raise Gap('held C conditional public memory needs a path-count rule')
        else:raise Gap('held C control/work statement unsupported '+n[0])
    stmt(tree)
    for j,(root,q) in enumerate(logical):
        if covered.get(j)!=set(range(maps['lanes'] if 'lane' in names(q) else 1)):raise Gap('C public words incomplete')
    for path,n in walk(tree):
        if n and n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')) and id(n) not in approved:raise Gap('C coordinate escapes proved public address '+path)
    return {'status':'pass','sites':sites,'source':'all actual C public reads/writes and complete AST coordinate uses','duplicate_reads':'syntactic replicated scalar pack reads may be CSE; actual LLVM issued traffic counted independently'}
