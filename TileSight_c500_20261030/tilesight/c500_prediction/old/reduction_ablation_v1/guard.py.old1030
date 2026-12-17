"""Record file reads and deny measurement/executable/runtime paths in CPU workers."""
import os,sys
def install(denied=()):
    roots=[os.path.realpath(x) for x in denied]
    events={'denied_roots':roots,'forbidden_attempts':0,'runtime_import_attempts':0,'reads':[]}
    seen=set()
    def audit(event,args):
        if event=='import' and args and str(args[0]).split('.')[0] in ('torch','tileops','tilelang'):
            events['runtime_import_attempts']+=1;raise PermissionError('target runtime prohibited')
        if event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes,os.PathLike)):
            p=os.path.realpath(os.fsdecode(args[0]));parts=p.split(os.sep);name=parts[-1].lower()
            if any(p==r or p.startswith(r+os.sep) for r in roots):raise PermissionError('original root denied '+p)
            if name in ('result.json','samples.csv','samples.json','mcpti_activity.json','executable.so','params.pkl') or name.endswith(('.pkl','.pickle')) or any(x in parts for x in ('comparison','measurement_evidence')):
                events['forbidden_attempts']+=1;raise PermissionError('measurement/executable read denied '+p)
            if event=='open':
                mode=args[1] if len(args)>1 else None;flags=args[2] if len(args)>2 else 0
                reading=(isinstance(mode,str) and 'r' in mode) or (mode is None and isinstance(flags,int) and flags & os.O_ACCMODE == os.O_RDONLY)
                if reading and p not in seen:seen.add(p);events['reads'].append(p)
    sys.addaudithook(audit)
    return events
