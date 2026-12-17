"""Actual launch/ABI/contiguous public-view admission for fixed windows."""
import ast,math
from .static import tir_model,maca_model,host_model,llvm_module,name,UnsupportedSyntax
from ..window_source import choose_native
from ..direct_address import Gap
from ..families.compiled import need,DT

def public_view(by,t,m,h,maps):
    # This is a source-backed contiguous reshape, not a shape-product guess.
    artifact=by.get('wrapper_window_kernel');need(artifact is not None,'window frozen kernel wrapper missing')
    records=by['resolved'].payload;need(len(records)==1 and records[0]['source_sha256']==artifact.receipt.sha256,'resolved wrapper hash identity differs')
    hashes=by['source_hashes'].payload;need(artifact.receipt.sha256 in hashes.values(),'wrapper lacks historical source hash anchor')
    tree=ast.parse(artifact.payload);classes={n.name:n for n in tree.body if isinstance(n,ast.ClassDef)};selected=records[0]['class'].split('.')[-1];chain=[];found=[]
    while selected in classes and selected not in chain:
        chain.append(selected);cl=classes[selected];found=[n for n in cl.body if isinstance(n,ast.FunctionDef) and n.name=='forward']
        if found:break
        need(len(cl.bases)==1,'ambiguous wrapper inheritance');selected=name(cl.bases[0])
    need(len(found)==1,'resolved wrapper forward absent');fn=found[0]
    expected=ast.parse('''def forward(self, x):
 self._require_cuda(x=x)
 kernel = self.kernel(self.config["block_ol"], self.config["threads"])
 rows = kernel(x.contiguous().view(self.n * self.c_in, self.l_in))
 return type(self)._shaped(rows, (self.n, self.c_in, self.out_l))
''').body[0]
    need(ast.dump(ast.Module(body=fn.body,type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=expected.body,type_ignores=[]),include_attributes=False),'window wrapper transform/argument binding outside contiguous view domain')
    tensors=by['inputs'].payload['tensors'];need(len(tensors)==1,'window requires one actual public input');tensor=tensors[0];b=t['buffers'][maps['input']];shape=tuple(tensor['shape'])
    need(tensor['name']==maps['input'] and len(shape)==3 and b['shape']==(shape[0]*shape[1],shape[2]) and b['dtype']==tensor['dtype'] and tuple(tensor['stride'])==tuple(math.prod(shape[i+1:]) for i in range(3)),'public NCL contiguous view association differs')
    return tensor,{'kind':'frozen kernel contiguous().view(N*C,L); actual public input contiguous, zero-offset alias','source_id':artifact.id,'sha256':artifact.receipt.sha256,'inherited_class_chain':chain,'public_shape':shape,'core_shape':b['shape'],'scope':'core ABI tensor x; outer operator selection is retained separately, not executed'}

def model(bundle):
    need(bundle.status=='ready','window evidence not ready');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts})
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'window compiler domain')
    t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);r=by['actual_config'].payload['resources'];ll=llvm_module(by['llvm'].payload,m['symbol'])
    need(t['grid']==tuple(r['grid_'+x] for x in 'xyz') and t['block']==tuple(r['block_'+x] for x in 'xyz') and m['threads']==math.prod(t['block']) and not m['shared'] and r['dynamic_shared_memory_bytes']==0,'window actual launch/shared')
    need([v for _,v in h['launch_integers']]==[l['extent'] for l in t['loops'] if l['binding'] and l['binding'].startswith('blockIdx.')]+list(t['block']),'window host launch conflict')
    pub={k:b for k,b in t['buffers'].items() if b['scope']=='global'};expected=tuple((next(k for k,b in pub.items() if b['handle']==a),i) for i,a in enumerate(t['args']))
    need(h['public_order']==expected and all(formal==actual and actual in pub for formal,actual,pos in h['bindings']),'window host/public/core binding')
    need(len(ll['reachable'])==1 and '"target-cpu"="xcore1000"' in by['llvm'].payload,'window reachable helper/target')
    try:maps,native=choose_native(by,t,m,ll)
    except Gap as error:raise UnsupportedSyntax('window closed source/native domain: '+str(error)) from error
    tensor,binding=public_view(by,t,m,h,maps);maps.update(public_tensor=tensor,public_binding=binding,native_proof=native)
    return (by,t,m,h,ll,r),maps
