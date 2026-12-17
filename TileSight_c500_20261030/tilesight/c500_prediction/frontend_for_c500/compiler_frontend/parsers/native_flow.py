"""Finite native CFG proofs; no source execution or timing assumptions."""

def once_on_all_completions(fn,instruction):
 blocks=tuple(fn['blocks']);successors={b:set()for b in blocks}
 for i in fn['instructions']:successors[i['block']].update(i['successors'])
 entry=blocks[0];reachable=set();todo=[entry]
 while todo:
  b=todo.pop()
  if b in reachable:continue
  reachable.add(b);todo.extend(successors[b])
 predecessors={b:set()for b in reachable}
 for b in reachable:
  for child in successors[b]:
   if child in reachable:predecessors[child].add(b)
 dom={b:({entry}if b==entry else set(reachable))for b in reachable};changed=True
 while changed:
  changed=False
  for b in blocks:
   if b not in reachable or b==entry:continue
   ps=predecessors[b];new={b}|(set.intersection(*(dom[p]for p in ps))if ps else set())
   if new!=dom[b]:dom[b]=new;changed=True
 block=instruction['block'];exits={i['block']for i in fn['instructions']if i['opcode']=='ret'and i['block']in reachable}
 if block not in reachable or not exits or any(block not in dom[b]for b in exits):raise ValueError('native instruction does not dominate every normal completion')
 seen=set();todo=list(successors[block])
 while todo:
  b=todo.pop()
  if b==block:raise ValueError('native instruction lies on a cycle, not once per entry')
  if b in seen:continue
  seen.add(b);todo.extend(successors[b])
 return {'schema':'ts-c500.native-once-domain/1','entry':entry,'instruction':instruction['id'],'block':block,'normal_exits':tuple(sorted(exits)),'proof':'instruction block dominates every reachable normal completion and is outside every CFG cycle; within-block native instruction is a single static site','claim':'once on each normally completing kernel invocation, not a hardware issue/timing certificate'}
