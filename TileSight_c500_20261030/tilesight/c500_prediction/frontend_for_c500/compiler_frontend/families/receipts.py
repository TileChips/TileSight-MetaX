"""Typed registration receipts for structurally selected, qualified family plugins."""
import re
from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,TYPE_RE
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ..parsers.static import split_args

def scalar_catalog(a,*,name,signature,dtype,features,math,memory,sync,count,limits):
 refs=a.source_all();rule=Rule('m2.'+name,'1','family',SupportDomain(TARGET,(COMPILER,),(signature,),(dtype,),('cta',),features),(dtype,),(dtype,),math,memory,sync,count,'unique native scalar/SFU lane equivalents and explicit source traffic/collective policy, no targettiming',refs,'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,signature,dtype,'cta',features,refs),'family');decl={}
 for line in a.by['llvm'].payload.splitlines():
  found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
  if found:decl[found[2]]=(re.findall(TYPE_RE,found[1])[-1],tuple(re.match(TYPE_RE,x)[0] for x in split_args(found[3]) if x))
 intr=[]
 for symbol in sorted({c for fn in a.ll['reachable'] for i in fn['instructions'] for c in i['callees']}):
  if symbol not in decl:raise ValueError('unregistered external target declaration '+symbol)
  ret,args=decl[symbol];sites=[i for fn in a.ll['reachable'] for i in fn['instructions'] if symbol in i['callees']];intr.append(IntrinsicReceipt(symbol,ret,args,tuple(v['id'] for v in sites),'complete admitted source/native macro plus actual typed target signature','actual typed codec/address/collective effects','explicit source/thread/literal native count and unique primitive ownership','independent complete IR/Program/value audit mandatory',tuple(a.src('llvm',v['line'])[0] for v in sites)))
 return CatalogReceipt('ts-c500.production-rules/3',match,name,features,(rule,),(),tuple(intr),tuple(limits))
