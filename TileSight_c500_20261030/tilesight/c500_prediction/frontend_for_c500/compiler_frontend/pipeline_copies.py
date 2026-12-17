"""Actual input staging packets in the selected measured core, static only."""
import re
from .parsers.c_coordinates import guarded_lines
from .parsers.copy_sites import named_storage_copy_sites,integer
from .parsers.c_coordinate_ir import typed_coordinate
from .parsers.static import UnsupportedSyntax

def staging(data,p):
 by,t,m,h,ll,r=data;text=p['projection']['MACA'];records=guarded_lines(text);byline={r.line:r for r in records};roots=set(t['buffers'])|{v['buffer']for v in m['private_arrays']}|{'weight_flat','out_flat','out_nchw'};rows=named_storage_copy_sites(text,roots);bounds={'bx':(0,0),'by':(0,p['selection'].core.grid[1]-1),'bz':(0,0),'tx':(0,255),**{v['variable']:(0,v['extent']-1)for v in m['loops']}};shared={'data_shared','weight_shared'};globals={'weight_flat',p['x_materialized']};events=[]
 def expr(text):return typed_coordinate(text,bounds).expression
 for rec in records:
  vector=next((v for v in rows if v['line']==rec.line and v['left']and v['left']['buffer']in shared),None);scalar=re.search(r'\(\((?:half_t|bfloat16_t)\*\)(data_shared|weight_shared)\)\[([^\]]+)\] = (.*?);',rec.text)
  if not vector and not scalar:continue
  dst=vector['left']['buffer']if vector else scalar[1];target=vector['left']['offset']if vector else expr(scalar[2]);width=vector['left']['bytes']//2 if vector else 1;rhs=rec.text.split('=',1)[1].strip().rstrip(';').strip();src=None;offset=None;read=rec
  if vector and vector['right']and vector['right']['buffer']in globals:src=vector['right']['buffer'];offset=vector['right']['offset']
  else:
   for root in globals:
    match=re.search(r'\b'+re.escape(root)+r'\[([^\]]+)\]',rhs)
    if match:src=root;offset=expr(match[1])
   if src is None:
    if not re.fullmatch(r'\w+',rhs):raise UnsupportedSyntax('input packet source is not direct/conditional named value')
    choices=[]
    for prior in records:
     if prior.line>=rec.line:break
     if not prior.text.startswith(rhs+' ='):continue
     v=next((v for v in rows if v['line']==prior.line and v['right']and v['right']['buffer']in globals),None)
     if v:choices.append((prior,v['right']['buffer'],v['right']['offset'],v['right']['bytes']//2))
     else:
      for root in globals:
       match=re.search(r'\b'+re.escape(root)+r'\[([^\]]+)\]',prior.text)
       if match:choices.append((prior,root,expr(match[1]),1))
    if len(choices)!=1:raise UnsupportedSyntax('conditional input staging packet has ambiguous/missing real load')
    read,src,offset,W=choices[0]
    if W!=width:raise UnsupportedSyntax('staging packet changes vector width')
  if dst=='weight_shared'and src!='weight_flat'or dst=='data_shared'and src!=p['x_materialized']:raise UnsupportedSyntax('input staging root mismatch')
  events.append({'line':rec.line,'read_line':read.line,'source':src,'source_offset':offset,'destination':dst,'destination_offset':target,'width':width,'loops':rec.loops,'guards':tuple((expr(condition),truth)for condition,truth in read.guards)})
 if not events or {e['destination']for e in events}!=shared:raise UnsupportedSyntax('input staging inventory incomplete')
 return events,records,rows,bounds
