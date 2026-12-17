"""Independent raw buffer facts for the registered signed-byte reduction domain."""
import math,re
DT={'float16':'fp16','bfloat16':'bf16','float32':'fp32','int8':'i8'}
CT={'half_t':'fp16','bfloat16_t':'bf16','float':'fp32','signed char':'i8'}
def expected_buffers(by,t,m):
 arrays={v['buffer']:v for v in m['private_arrays']};text=by['compile_input'].payload
 for match in re.finditer(r'signed char (\w+)\[(\d+)\];',text):arrays[match[1]]={'buffer':match[1],'ctype':'signed char','elements':int(match[2])}
 result={}
 for key,v in t['buffers'].items():
  space='global' if v['scope']=='global' else 'shared' if v['scope'].startswith('shared') else 'private';shape=v['shape']
  if space=='private' and key in arrays:
   if CT[arrays[key]['ctype']]!=DT[v['dtype']]:raise ValueError('actual private storage dtype conflict '+key)
   shape=(arrays[key]['elements'],)
  stride=v['strides'] or tuple(math.prod(shape[i+1:]) for i in range(len(shape)));result[key]={'shape':shape,'strides':stride,'dtype':DT[v['dtype']],'space':space,'alias':None,'offset':None}
 for key,a in arrays.items():
  if key not in result:result[key]={'shape':(a['elements'],),'strides':(1,),'dtype':CT[a['ctype']],'space':'private','alias':None,'offset':None,'optional_source_temporary':True}
 for tensor in by['inputs'].payload['tensors']:
  if tensor['name']!='x' or tuple(tensor['shape'])!=t['buffers']['x']['shape'] or tuple(tensor['stride'])!=t['buffers']['x']['strides'] or DT[tensor['dtype']]!=result['x']['dtype']:raise ValueError('public tensor mathematical/storage/shape/stride association conflict')
 return result
