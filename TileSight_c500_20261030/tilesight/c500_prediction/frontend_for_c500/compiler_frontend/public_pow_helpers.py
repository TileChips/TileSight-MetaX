"""Closed public SDK math-DAG matching for original conditional Pow.

No standalone unknown target-intrinsic interpretation. Qualified helper ideal
values are used in bounded CPU checks; complete native CFG/work is retained.
"""
import re,json,hashlib
from pathlib import Path
SSA=re.compile(r'%[\w.$-]+')
def normalized(text):
 text=re.sub(r',\s*![\w.]+\s*!\d+','',text);text=re.sub(r'\s+#\d+\s*$','',text);text=re.sub(r'\b(?:tail|contract|noundef)\s+','',text);return' '.join(text.split())
def match_dag(fn,body):
 rows={};output=None
 for line in body.splitlines():
  line=line.strip()
  if ' = 'in line:
   key,rhs=line.split(' = ',1);rows[key[1:]]=normalized(rhs)
  if line.startswith('ret float %'):output=line.split('%')[1]
 if not output:raise ValueError('public helper output is not a pure DAG')
 table={i['result']:i for i in fn['instructions']if i['result']};matches=[]
 for candidate in table:
  mapping={};used=set();zero_alias=[]
  def compare(p,a):
   if p in mapping:
    if mapping[p]!=a:raise ValueError('shared helper edge mismatch')
    return
   mapping[p]=a
   if p=='x':return
   if a not in table:raise ValueError('helper instruction missing')
   want=rows[p];actual=normalized(table[a]['text'].split(' = ',1)[-1]);pa=SSA.findall(want);aa=SSA.findall(actual)
   if SSA.sub('%SSA',want)!=SSA.sub('%SSA',actual):raise ValueError('typed helper opcode/constant/predicate mismatch')
   used.add(a)
   if p=='cmp7'and'fcmp oeq float'in want and'0.000000e+00'in want:
    zero_alias.append(aa[0][1:]);return
   alternatives=[aa]
   if len(aa)==2 and actual.startswith(('fadd ','fmul ')):alternatives.append(aa[::-1])
   saved=(dict(mapping),set(used),list(zero_alias))
   for option in alternatives:
    mapping.clear();mapping.update(saved[0]);used.clear();used.update(saved[1]);zero_alias[:]=saved[2]
    try:
     for v,w in zip(pa,option):compare(v[1:],w[1:])
     return
    except ValueError:pass
   raise ValueError('helper operand dataflow mismatch')
  try:
   compare(output,candidate)
   for arg in zero_alias:
    if arg!=mapping['x']:
     root=table.get(mapping['x']);
     if not root or root['callees']!=('llvm.fabs.f32',)or root['operands']!=(arg,):raise ValueError('unproved zero-test/fabs equivalence')
   if len(used)!=len(rows):raise ValueError('helper expansion merged or missing')
   for ins in fn['instructions']:
    if ins['result']in used:continue
    escape=(set(ins['operands'])&used)-{candidate}
    allowed={k for k in used if table[k]['opcode']=='bitcast'and table[k]['operands']==(mapping['x'],)}
    if escape-allowed:raise ValueError('internal helper value escapes macro')
   matches.append({'input':mapping['x'],'output':candidate,'covered_ssa':sorted(used),'zero_fabs_equivalence':zero_alias,'scope':'complete pure public helper DAG; only alpha names, call/debug flags, commutative FP add/mul and fabs zero-test equivalence normalized; ideal value/class, not NaN payload/FTZ/ULP certification'})
  except (ValueError,KeyError):continue
 return matches

def qualify(fn,provider):
 if provider['schema']!='ts-c500.public-pow-helper-provider/1':raise ValueError('helper provider contract version')
 for name,record in provider['helpers'].items():
  if hashlib.sha256(record['body'].encode()).hexdigest()!=record['sha256']:raise ValueError('public helper body hash drift')
 log=match_dag(fn,provider['helpers']['mc_math_func_log2f']['body']);exp=match_dag(fn,provider['helpers']['mc_math_func_exp2f']['body'])
 # Pow has three source magnitude paths per logical lane. LLVM may share
 # qualified identical helpers; exact counts are closed by compiler fixture.
 if not log or not exp:raise ValueError('public log2f/exp2f full DAG correspondence absent')
 finite=provider['helpers']['mc_math_func_isfinitef']['body']
 if not re.search(r'@llvm.mxc.kindof.f32.i32\(float %x, i32 504\)',finite)or'ret i32 %conv'not in finite:raise ValueError('public fixed finite-test context changed')
 return{'rule':'maca3.5.3.20.pow.public_helpers.closed/1','log2f':log,'exp2f':exp,'finite_context':'SDK isfinitef exactly kindof(x,504), zext, ret; only this fixed full context is qualified','fmodf':'complete cyclic specialized graph independently checked by loop/constant/SSA contract; denominator2 and nonnegative rounded input transformations recorded','value_boundary':'ideal public helper value; no arbitrary kindof mask/get.exp/get.mant interpreter, final hardware ULP/FTZ or original-input dynamic trips claim'}
