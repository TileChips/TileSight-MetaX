"""Qualified scalar adaptive-average bins; complete authored source and targetgraph.

Original7->1 and56->6 implementations only. No archived Python execution,
Program or timing reads. All bin bounds are mathematically proved full.
"""
import ast,json,math
from .contract_paths import CONTRACTS_DIR
from .norm_reduction_contract import need,c_tokens,native_graph
from .parsers.static import tir_model,maca_model,host_model,llvm_module,UnsupportedSyntax

def source_template(N,C,H,P,dt):
 shape=(N,C,H,H);oshape=(N,C,P,P);strides=(C*H*H,H*H,H,1);ostrides=(C*P*P,P*P,P,1);total=N*C*P*P;K=7 if P==1 else 10
 if P==1:
  body=f'''for i in T.parallel(256):
    channel_batch_idx: T.int32 = bx * 256 + i
    if channel_batch_idx < {total}:
        c_idx: T.int32 = channel_batch_idx % {C}
        batch: T.int32 = channel_batch_idx // {C}
        sum_val[0] = T.float32(0.0)
        for kh, kw in T.grid(7, 7):
            if kh < 7 and kw < 7:
                sum_val[0] = sum_val[0] + T.Cast("float32", x[batch, c_idx, kh, kw])
        out[batch, c_idx, 0, 0] = T.Cast("{dt}", sum_val[0] / T.float32(49.0))'''
 else:
  body=f'''for i in T.parallel(256):
    out_idx: T.int32 = bx * 256 + i
    if out_idx < {total}:
        ow: T.int32 = out_idx % {P}
        spatial_idx: T.int32 = out_idx // {P}
        oh: T.int32 = spatial_idx % {P}
        channel_batch_idx: T.int32 = spatial_idx // {P}
        c_idx: T.int32 = channel_batch_idx % {C}
        batch: T.int32 = channel_batch_idx // {C}
        ih_start: T.int32 = oh * {H} // {P}
        ih_end: T.int32 = ((oh + 1) * {H} + {P} - 1) // {P}
        iw_start: T.int32 = ow * {H} // {P}
        iw_end: T.int32 = ((ow + 1) * {H} + {P} - 1) // {P}
        sum_val[0] = T.float32(0.0)
        for kh, kw in T.grid(10, 10):
            if ih_start + kh < ih_end and iw_start + kw < iw_end:
                sum_val[0] = sum_val[0] + T.Cast("float32", x[batch, c_idx, ih_start + kh, iw_start + kw])
        bin_size: T.int32 = (ih_end - ih_start) * (iw_end - iw_start)
        out[batch, c_idx, oh, ow] = T.Cast("{dt}", sum_val[0] / T.Cast("float32", bin_size))'''
 root='T.reads()\nT.writes()\nsum_val = T.sblock_alloc_buffer((1,), scope="local.var")\n'+body
 return f'''@T.prim_func
def _adaptive_avg_pool2d_main(x_handle: T.handle, out_handle: T.handle):
    x = T.match_buffer(x_handle, {shape!r}, "{dt}", strides={strides!r})
    out = T.match_buffer(out_handle, {oshape!r}, "{dt}", strides={ostrides!r})
    for bx in T.thread_binding({total//256}, thread="blockIdx.x"):
        for tx in T.thread_binding(256, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''+ '\n'.join(' '*24+v for v in root.splitlines())+'\n'
def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','admitted scalar bins required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);need(set(t['buffers'])=={'x','out','sum_val'},'scalar adaptive-average source buffer signature');x=t['buffers']['x'];out=t['buffers']['out'];need(len(x['shape'])==len(out['shape'])==4,'rank4 adaptive bins');N,C,H,W=x['shape'];P,Q=out['shape'][2:];dt=x['dtype'];need(H==W and P==Q and (H,P) in ((7,1),(56,6)) and out['shape'][:2]==(N,C) and dt in ('float16','bfloat16') and out['dtype']==dt and N*C*P*P%256==0,'original full-bin dimensions/storage domain');need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(N,C,H,P,dt)),include_attributes=False),'complete TIR bin math/control/buffer/address conflict');K=7 if P==1 else 10;bounds=[(o*H//P,((o+1)*H+P-1)//P) for o in range(P)];need(all(b-a==K and 0<=a<b<=H for a,b in bounds),'all real source bin guards must be proved active');m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];grid=(N*C*P*P//256,1,1);need(t['grid']==grid and t['block']==(256,1,1) and m['threads']==256 and tuple(r['grid_'+k] for k in 'xyz')==grid and tuple(r['block_'+k] for k in 'xyz')==(256,1,1) and r['dynamic_shared_memory_bytes']==0 and not m['shared'],'actual launch/resource conflict');need(h['bindings']==(('out','out',0),('x','x',1)) and h['public_order']==(('x',0),('out',1)) and [v for _,v in h['launch_integers']]==[grid[0],256,1,1],'actual host/public/core binding identity');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and len(ll['reachable'])==1,'qualified compiler and helper reachability');f={'N':N,'C':C,'H':H,'P':P,'K':K,'dtype':dt,'total':N*C*P*P,'bin_bounds':bounds}
 if reference_required:
  path=CONTRACTS_DIR/('adaptive_average_'+dt+'_'+str(H)+'_'+str(P)+'.json');need(path.is_file(),'unregistered full scalar bin macro');ref=json.loads(path.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete actual C bin/control/math/address conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete native typed SSA/CFG/bin math/control/address conflict')
 return (by,t,m,h,ll,r),f
