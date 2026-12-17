"""Static source/ABI contract for the archived BatchNorm inference core.

This contract covers only the two observed channel counts, two storage dtypes,
and original launch. Archived wrappers are parsed as text; no module is
imported and no saved input payload is loaded.
"""
import ast
import json
from .contract_paths import CONTRACTS_DIR

from .additive_contract import c_tokens
from .prod_contract import native_graph
from .parsers.static import tir_model, maca_model, host_model, llvm_module, UnsupportedSyntax
from .families.compiled import models as compiled_models


def need(ok, message):
    if not ok:
        raise UnsupportedSyntax('closed BatchNorm inference: ' + message)


def source_template(elements, channels, dtype):
    return f'''@T.prim_func
def _bn_fwd_infer(x_handle: T.handle, weight_handle: T.handle, bias_handle: T.handle, running_mean_handle: T.handle, running_var_handle: T.handle, y_handle: T.handle):
    x = T.match_buffer(x_handle, ({elements},), "{dtype}", strides=(1,))
    weight = T.match_buffer(weight_handle, ({channels},), strides=(1,))
    bias = T.match_buffer(bias_handle, ({channels},), strides=(1,))
    running_mean = T.match_buffer(running_mean_handle, ({channels},), strides=(1,))
    running_var = T.match_buffer(running_var_handle, ({channels},), strides=(1,))
    y = T.match_buffer(y_handle, ({elements},), "{dtype}", strides=(1,))
    for bx in T.thread_binding(256, thread="blockIdx.x"):
        for tx in T.thread_binding(256, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
                        T.reads()
                        T.writes()
                        scale = T.sblock_alloc_buffer(({channels},), scope="shared.dyn")
                        shift = T.sblock_alloc_buffer(({channels},), scope="shared.dyn")
                        v = T.sblock_alloc_buffer((4,), "{dtype}", scope="local")
                        o = T.sblock_alloc_buffer((4,), "{dtype}", scope="local")
                        for c in range(1):
                            ch: T.int32 = c * 256 + tx
                            if ch < {channels}:
                                sc: T.float32 = weight[ch] / T.sqrt(running_var[ch] + T.float32(1.0000000000000001e-05))
                                scale[ch] = sc
                                shift[ch] = bias[ch] - running_mean[ch] * sc
                        T.tvm_storage_sync("shared")
                        for k in range(2):
                            base: T.int32 = bx * 2048 + (k * 256 + tx) * 4
                            if base + 4 <= {elements}:
                                for i in T.vectorized(4):
                                    v[i] = x[base + i]
                                ch: T.int32 = base // 1024 % {channels}
                                for i in range(4):
                                    o[i] = T.Cast("{dtype}", T.Cast("float32", v[i]) * scale[ch] + shift[ch])
                                for i in T.vectorized(4):
                                    y[base + i] = o[i]
                            else:
                                for i in range(4):
                                    if base + i < {elements}:
                                        ch: T.int32 = (base + i) // 1024 % {channels}
                                        y[base + i] = T.Cast("{dtype}", T.Cast("float32", x[base + i]) * scale[ch] + shift[ch])
'''


def c_template(channels, dtype):
    storage = 'half_t' if dtype == 'float16' else 'bfloat16_t'
    mask = channels // 2 - 1
    offset = channels * 4
    return f'''extern "C" __global__ void __launch_bounds__(256, 1) _bn_fwd_infer_kernel(const float* __restrict__ bias, const float* __restrict__ running_mean, const float* __restrict__ running_var, const float* __restrict__ weight, const {storage}* __restrict__ x, {storage}* __restrict__ y) {{
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* scale = ((void*)((char*)buf_dyn_shmem + 0));
  void* shift = ((void*)((char*)buf_dyn_shmem + {offset}));
  {storage} v[4];
  {storage} o[4];
  if (((int)threadIdx.x) < {channels}) {{
    ((float*)scale)[((int)threadIdx.x)] = (weight[((int)threadIdx.x)] / sqrtf((running_var[((int)threadIdx.x)] + 0x1.4f8b588e368f1p-17f)));
    ((float*)shift)[((int)threadIdx.x)] = (bias[((int)threadIdx.x)] - (running_mean[((int)threadIdx.x)] * (weight[((int)threadIdx.x)] / sqrtf((running_var[((int)threadIdx.x)] + 0x1.4f8b588e368f1p-17f)))));
  }}
  __syncthreads();
  for (int k = 0; k < 2; ++k) {{
    *(uint2*)(v + 0) = *(uint2*)(x + (((((int)blockIdx.x) * 2048) + (k * 1024)) + (((int)threadIdx.x) * 4)));
    for (int i = 0; i < 4; ++i) {{
      o[i] = (({storage})((((float)v[i]) * ((float*)scale)[(((((int)blockIdx.x) & {mask}) * 2) + k)]) + ((float*)shift)[(((((int)blockIdx.x) & {mask}) * 2) + k)]));
    }}
    *(uint2*)(y + (((((int)blockIdx.x) * 2048) + (k * 1024)) + (((int)threadIdx.x) * 4))) = *(uint2*)(o + 0);
  }}
}}'''


def _method(tree, class_name, method_name, arguments):
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    need(len(classes) == 1, 'frozen wrapper class ' + class_name + ' is absent or ambiguous')
    methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == method_name]
    need(len(methods) == 1 and [a.arg for a in methods[0].args.args] == arguments,
         'frozen wrapper method signature conflict: ' + class_name + '.' + method_name)
    return methods[0]


def _without_docstring(body):
    return body[1:] if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str) else body


def public_view_proof(by, t, m, h, ll, resources):
    """Prove original public NCHW input/output roots around a flat core view."""
    need(all(k in by for k in ('inputs', 'wrapper_operator_leaf', 'wrapper_kernel_leaf')),
         'frozen inference wrapper evidence missing')
    tensors = {v['name']: v for v in by['inputs'].payload['tensors']}
    need(set(tensors) == {'x', 'weight', 'bias', 'running_mean', 'running_var'},
         'public input set differs from inference ABI')
    x = tensors['x']; shape = tuple(x['shape']); strides = tuple(x['stride'])
    dtype = x['dtype']; channels = t['buffers']['weight']['shape'][0]
    need(shape in ((8, 64, 32, 32), (4, 128, 32, 32)) and shape[1] == channels,
         'original public tensor/channel domain')
    need(dtype in ('float16', 'bfloat16') and x.get('actual_shape') == list(shape) and
         x.get('actual_dtype') == 'torch.' + dtype,
         'public input shape/storage dtype differs from actual tensor metadata')
    expected_strides = tuple(__import__('math').prod(shape[i+1:]) for i in range(len(shape)))
    need(strides == expected_strides and tuple(t['buffers']['x']['shape']) == (__import__('math').prod(shape),),
         'public contiguous flat-core view proof failed')
    for name in ('weight', 'bias', 'running_mean', 'running_var'):
        item = tensors[name]
        need(tuple(item['shape']) == (channels,) and item['dtype'] == 'float32' and
             tuple(item['stride']) == (1,) and item.get('actual_shape') == [channels] and
             item.get('actual_dtype') == 'torch.float32',
             'public FP32 channel parameter binding conflict: ' + name)

    op_tree = ast.parse(by['wrapper_operator_leaf'].payload)
    op = _method(op_tree, 'BatchNormFwdOp', 'forward',
                 ['self', 'x', 'running_mean', 'running_var', 'weight', 'bias'])
    op_body = _without_docstring(op.body)
    expected_op = ast.parse('def f(self,x,running_mean,running_var,weight,bias):\n return self._wrapped(x,running_mean,running_var,weight,bias,self._instance_key)\n').body[0].body
    need(ast.dump(op_body[-1], include_attributes=False) == ast.dump(expected_op[0], include_attributes=False) and len(op_body) == 1,
         'operator forward argument order/dispatch conflict')

    kernel_tree = ast.parse(by['wrapper_kernel_leaf'].payload)
    infer = _method(kernel_tree, 'BatchNormFwdInferKernel', 'forward',
                    ['self', 'x', 'running_mean', 'running_var', 'weight', 'bias'])
    body = _without_docstring(infer.body)
    assignments = [node for node in body if isinstance(node, ast.Assign) and any(isinstance(v, ast.Name) and v.id == 'y' for v in node.targets)]
    returns = [node for node in body if isinstance(node, ast.Return)]
    expected_assign = ast.parse('y = self.kernel(self.config["threads"], self.config["num_per_thread"], self.config["steps"])(x.contiguous().reshape(-1), weight, bias, running_mean, running_var)').body[0]
    expected_return = ast.parse('return y.reshape(x.shape)').body[0]
    cuda_calls = [node for node in body if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and
                  isinstance(node.value.func, ast.Attribute) and node.value.func.attr == '_require_cuda']
    need(len(assignments) == len(returns) == len(cuda_calls) == 1 and
         ast.dump(assignments[0], include_attributes=False) == ast.dump(expected_assign, include_attributes=False) and
         ast.dump(returns[0], include_attributes=False) == ast.dump(expected_return, include_attributes=False),
         'frozen inference core flatten/order/output reshape conflict')
    need(m['parameters'] == ('bias', 'running_mean', 'running_var', 'weight', 'x', 'y') and
         h['bindings'] == (('bias','bias',0),('running_mean','running_mean',1),('running_var','running_var',2),
                           ('weight','weight',3),('x','x',4),('y','y',5)),
         'packed host/core binding is not the frozen public inference order')

    roles = ('wrapper_operator_leaf', 'wrapper_kernel_leaf')
    locator = 'BatchNormFwdOp.forward + BatchNormFwdInferKernel.forward'
    out = dict(x, strides=strides, source_roles=roles, proof_locator=locator, input_locator='/tensors/x')
    out_y = {'name':'y', 'shape':shape, 'dtype':dtype, 'stride':strides, 'strides':strides,
             'source_roles':roles, 'proof_locator':locator,
             'input_locator':'/tensors/x via inference forward return y.reshape(x.shape)',
             'public_identity':'public_output'}
    return {'x': out, 'y': out_y}


def validate_sources(bundle, reference_required=True):
    need(bundle.status == 'ready', 'trusted compiler evidence required')
    # `compiled.models` checks the recorded compile/JIT/host/config chain and
    # accepts shape changes only through this independently structured proof.
    by,t,m,h,ll,r = compiled_models(bundle, public_view_proof=public_view_proof)
    need(set(k for k,v in t['buffers'].items() if v['scope']=='global') ==
         {'x','weight','bias','running_mean','running_var','y'},
         'public/core buffer inventory conflict')
    c = t['buffers']['weight']['shape'][0]; elements=t['buffers']['x']['shape'][0]; dt=t['buffers']['x']['dtype']
    need(c in (64,128) and elements == 524288 and dt in ('float16','bfloat16'),
         'original channels/elements/storage domain')
    need(ast.dump(t['tree'],include_attributes=False) ==
         ast.dump(ast.parse(source_template(elements,c,dt)),include_attributes=False),
         'complete TIR formula/control/address/buffer template conflict')
    need(by['compile_input'].payload == by['generated'].payload,
         'generated and actual compile-input sources disagree')
    need(m['threads']==256 and t['grid']==(256,1,1) and t['block']==(256,1,1) and
         tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],
         'actual launch mismatch')
    need(r['dynamic_shared_memory_bytes']==2*c*4, 'shared parameter staging byte extent conflict')
    from .shared_layout import validate_layout
    validate_layout(t,m,r,by['compile_input'].payload,{'scale':0,'shift':c*4})
    need({v['variable']:v['extent'] for v in m['loops']} == {'k':2,'i':4},
         'actual compiled loop extent conflict')
    need(len(m['barrier_lines'])==1 and len(ll['reachable'])==1,
         'one core and one compiled CTA barrier required')
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and
         'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],
         'compiler version outside registered family')
    f={'channels':c,'elements':elements,'dtype':dt,'grid':t['grid'],'block':t['block'],
       'dynamic_shared':r['dynamic_shared_memory_bytes'],'values_per_thread':4,
       'tile_iterations':2,'original_public_shape':tuple(by['inputs'].payload['tensors'][0]['shape'])}
    if reference_required:
        path=CONTRACTS_DIR/('batch_norm_infer_'+dt+'_c'+str(c)+'.json')
        need(path.is_file(),'unregistered typed compiled inference macro')
        ref=json.loads(path.read_text())
        need(ref.get('contract')=='batch_norm_infer.native/1' and
             ref.get('tir_sha256')==by['tir'].receipt.sha256 and
             ref.get('compile_input_sha256')==by['compile_input'].receipt.sha256 and
             ref.get('generated_sha256')==by['generated'].receipt.sha256 and
             ref.get('llvm_sha256')==by['llvm'].receipt.sha256,
             'compiled source artifact identity differs from the registered original case')
        need(c_tokens(by['compile_input'].payload,m['symbol'])==c_tokens(c_template(c,dt),m['symbol']),
             'actual MACA code differs from the independently authored typed source template')
        need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],
             'complete actual C expression/control/address/source macro conflict')
        need(native_graph(ll['reachable'][0])==ref['native_graph'],
             'complete LLVM typed SSA/CFG/value/memory/sync graph conflict')
    return (by,t,m,h,ll,r),f
