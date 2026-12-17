"""Static evidence collection with byte-preserving archives and fail-closed publication.

Never executes archived Python/TIR, pickle or shared libraries. Never reads result,
samples, raw activities or report timing columns. All source paths in facts are local.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import sys

SPECIAL = '095_group_norm_fwd_s2_d2'
FIX = '095_group_norm_fwd/095_group_norm_fwd_s2_d2/runs/pack_maca_fix_20261029'
EXCLUDED = {'118_gemm_fp8_s1_d1', '118_gemm_fp8_s2_d1'}
REPORT = 'REPORT_SUPPLEMENT_AE_20261029.md'
SCHEMA = 'c500.static_evidence.v1'
SAFE_JSON = ('actual_configuration.json', 'inputs.json', 'invocation.json',
             'resolved_kernels.json', 'compile_invocations.json', 'jit_invocations.json',
             'source_hashes.json', 'environment.json', 'backend.json')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text())
def dump(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n'); tmp.replace(p)

def local(root, name):
    p = root / name
    if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
        raise ValueError('unsafe local artifact: '+str(name))
    return p

def parse_report(path):
    """Only positions 0,1,2,3,10 accessed. Durations/sample columns ignored."""
    rows = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if not re.match(r'^\|\s*\d{3}_\w+_s\d+_d\d+\s*\|', line): continue
        c = [s.strip() for s in line.strip().strip('|').split('|')]
        case, operator, dtype, status, link = c[0], c[1], c[2], c[3], c[10]
        m = re.search(r'\]\(([^)]+)\)', link)
        if not m: raise ValueError('Missing evidence link '+case)
        opdir = m[1].split('/')[0]
        if case == SPECIAL:
            selected = FIX
            if m[1].rstrip('/').removesuffix('/result.json') != FIX:
                raise ValueError('No.95 report link violates fixed rule')
        else: selected = opdir+'/'+case
        excluded = case in EXCLUDED
        if excluded != status.startswith('FAIL'): raise ValueError('Unexpected status '+case)
        rows.append(dict(case=case, operator=opdir, operator_label=operator, dtype_label=dtype,
                         measurement_status=status, measurement_scope='case_local_compile_fix' if case==SPECIAL else 'original_environment',
                         selected_evidence=selected, report_link=m[1], report_line=lineno,
                         admission='excluded' if excluded else 'candidate',
                         exclusion_reason='Original numerical correctness failure; unchanged tolerances; no Program/prediction/APE' if excluded else None,
                         historical_root='095_group_norm_fwd/095_group_norm_fwd_s2_d2 (historical FAIL, preserved)' if case==SPECIAL else None,
                         program_review='not_started', model_support='not_certified'))
    if len(rows)!=380 or len({r['case'] for r in rows})!=380: raise ValueError('Expected 380 unique report rows')
    if Counter(r['admission'] for r in rows) != {'candidate':378, 'excluded':2}: raise ValueError('Admission count')
    return rows

def guard_imports(root):
    paths={}
    for name, mod in list(sys.modules.items()):
        if name=='tilesight' or name.startswith('tilesight.'):
            f=getattr(mod,'__file__',None)
            if f:
                p=Path(f).resolve()
                if not p.is_relative_to(root.resolve()): raise RuntimeError('Nonisolated import '+name+': '+str(p))
                paths[name]=str(p.relative_to(root))
    return paths

def deny_original(root):
    # guard deliberately uses no reads of the old checkout, even for validation
    prefix=read(root/'provenance/baseline_manifest.json')['source_root']
    def hook(event,args):
        if event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes,os.PathLike)):
            p=os.path.abspath(os.fsdecode(args[0]))
            if p==prefix or p.startswith(prefix+os.sep): raise PermissionError('Original TS denied: '+p)
    sys.addaudithook(hook)

def verify_baseline(root, original=False):
    manifest=read(root/'provenance/baseline_manifest.json'); count=0
    for e in manifest['files']:
        p=local(root,e['path']); s=p.stat()
        if sha(p)!=e['sha256'] or s.st_size!=e['size'] or stat.S_IMODE(s.st_mode)!=e['mode'] or s.st_mtime_ns!=e['mtime_ns']:
            raise ValueError('Baseline drift '+e['path'])
        if p.is_symlink() or s.st_nlink!=1: raise ValueError('Shared baseline file '+e['path'])
        if original:
            q=Path(manifest['source_root'])/e['path']; t=q.stat()
            if sha(q)!=e['sha256'] or (t.st_dev,t.st_ino)==(s.st_dev,s.st_ino): raise ValueError('Original drift/shared inode '+e['path'])
        count+=1
    if original:
        src=manifest['source_root']
        for args,file in [(('status','--short','--untracked-files=all'),'upstream_status.txt'),(('diff','--binary','HEAD'),'upstream_diff.patch'),(('ls-files','--others','--exclude-standard'),'upstream_untracked.txt')]:
            now=subprocess.check_output(['git','-C',src,*args])
            if now!=(root/'provenance'/file).read_bytes(): raise ValueError('Original Git state drift '+file)
    return {'files':count,'bytes_modes_mtimes_preserved':True,'independent_physical_files':True,'original_rechecked':original}

def archive_file(src, dst, base, mappings):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists(): raise FileExistsError(dst)
    shutil.copy2(src,dst)
    digest=sha(dst)
    if digest!=sha(src): raise ValueError('Copy drift '+str(src))
    mappings.append({'original':str(src.resolve()), 'local':str(dst.relative_to(base)), 'sha256':digest})
    return dst

class Facts:
    def __init__(self, base): self.base=base;self.items=[];self.hashes={}
    def add(self,name,value,path=None,location=None,method='json_pointer',kind='direct_record',note=None):
        e={'name':name,'value':value,'kind':kind,'method':method,
           'source':str(path.relative_to(self.base)) if path else None,
           'location':location,'sha256':self.hashes.setdefault(str(path),sha(path)) if path and str(path) not in self.hashes else self.hashes.get(str(path))}
        if note: e['note']=note
        self.items.append(e);return e
    def lines(self,name,path,pattern,method='lexical_static_parse'):
        hits=[]
        for i,line in enumerate(path.read_text(errors='replace').splitlines(),1):
            if re.search(pattern,line):
                hits.append(self.add(name,line.strip(),path,{'line':i},method,'static_parse'))
        return hits
    def unknown(self,name,note): return self.add(name,None,method='not_proven',kind='unknown',note=note)

def extract_elf(path, dest, tools):
    dest.mkdir(parents=True,exist_ok=True)
    # Offline tool, no linking, compilation or target execution.
    cmd=[tools['objcopy']['path'],'--dump-section','.llvmbc='+str(dest/'kernel.llvmbc'),
         '--dump-section','.llvmcmd='+str(dest/'kernel.llvmcmd'),str(path)]
    r=subprocess.run(cmd,capture_output=True,text=True)
    if r.returncode: raise ValueError('objcopy: '+r.stderr)
    if not (dest/'kernel.llvmbc').is_file() or not (dest/'kernel.llvmcmd').is_file(): raise ValueError('missing embedded LLVM sections')
    dis=[tools['dis']['path'],str(dest/'kernel.llvmbc'),'-o',str(dest/'kernel.ll')]
    d=subprocess.run(dis,capture_output=True,text=True)
    if d.returncode: raise ValueError('llvm-dis: '+d.stderr)
    record={'input_sha256':sha(path),'commands':[cmd,dis],'tools':tools,
            'outputs':{n:sha(dest/n) for n in ('kernel.llvmbc','kernel.llvmcmd','kernel.ll')},
            'claim_scope':'embedded LLVM IR/command only; not final ISA, cache transactions, instruction fusion or scheduling proof'}
    dump(dest/'extraction.json',record);return record

def tool_versions():
    out={}
    for key,cmd in [('objcopy','llvm-objcopy'),('dis','llvm-dis')]:
        path=shutil.which(cmd) or '/opt/maca/mxgpu_llvm/bin/'+cmd
        out[key]={'path':str(Path(path).resolve()),'sha256':sha(path),
                  'version':subprocess.check_output([path,'--version'],text=True).strip()}
    return out

def walk_json(facts,name,value,path,pointer=''):
    if isinstance(value,dict):
        for k,v in value.items(): walk_json(facts,name+'.'+k,v,path,pointer+'/'+k)
    elif isinstance(value,list):
        for i,v in enumerate(value): walk_json(facts,name+'.'+str(i),v,path,pointer+'/'+str(i))
    else: facts.add(name,value,path,pointer)

def plan_differences(actual):
    diffs=[]
    stages=actual.get('planned_configuration',{}).get('stages',[])
    for i,k in enumerate(actual.get('kernels',[])):
        if i<len(stages):
            for key,v in stages[i].get('parameters',{}).items():
                av=k.get('config',{}).get(key,'__missing__')
                if v!=av: diffs.append({'key':key,'planned':v,'actual':av})
    return diffs

def extract_case(row, raw, output, rid, tools):
    base=output/row['operator']/row['case']/'runs'/rid
    if base.exists(): raise FileExistsError('Run must be fresh: '+str(base))
    base.mkdir(parents=True); dump(base/'run_state.json',{'state':'extracting','run_id':rid})
    if row['admission']=='excluded':
        dump(base/'exclusion.json',row);dump(base/'run_state.json',{'state':'excluded','run_id':rid});return {**row,'archive':str(base.relative_to(output)), 'extraction_status':'excluded'}
    source=raw/row['selected_evidence']; mappings=[]; facts=Facts(base); diagnostics=[]; blockers=[]; conflicts=[]
    try:
        for n in SAFE_JSON:
            p=source/n
            if p.exists(): archive_file(p,base/'evidence'/n,base,mappings)
            else: diagnostics.append({'kind':'missing','path':n})
        for dirname in ['compilation','source']:
            for p in sorted((source/dirname).rglob('*')):
                if p.is_file(): archive_file(p,base/'evidence'/p.relative_to(source),base,mappings)
        for name in ['worker_snapshot.py','worker_fix.py','supplement_roles_snapshot.py']:
            if (source/name).exists(): archive_file(source/name,base/'evidence'/name,base,mappings)
        ev=base/'evidence'; actual=read(ev/'actual_configuration.json')
        for key,value in actual.items():
            if key in ('planned_configuration','configuration_differences'): continue
            walk_json(facts,'actual.'+key,value,ev/'actual_configuration.json','/'+key)
        for f in facts.items:
            if f['name'].startswith('actual.resources.'):
                f['kind']='recorded_derived' if f['name'].endswith('.threads') else 'direct_record'
                f['note']='actual_configuration resource archive; original raw activity timing records intentionally not read'
            elif '.num_per_thread' in f['name'] or f['name'] in ('actual.threads',):
                f['kind']='configuration_record';f['note']='constructor/resolved config; not MCPTI directly collected'
        for name in ['inputs','invocation','resolved_kernels','jit_invocations','compile_invocations']:
            walk_json(facts,name,read(ev/(name+'.json')),ev/(name+'.json'))
        diffs=plan_differences(actual)
        if diffs:
            facts.add('planning_vs_actual',diffs,ev/'actual_configuration.json','/planned_configuration',kind='conflict',method='compare_planned_to_resolved',note='Plan is not runtime truth; approved differences remain explicit')
        inp=read(ev/'inputs.json'); resolved=read(ev/'resolved_kernels.json'); environment=read(ev/'environment.json')
        kernels=sorted((ev/'compilation').glob('jit_*/generated_kernel.maca'))
        tirs=sorted((ev/'compilation').glob('jit_*/tir.py'));hosts=sorted((ev/'compilation').glob('jit_*/generated_host.cpp'))
        compiles=read(ev/'compile_invocations.json'); binary_records=[]; associations=[]
        for i,c in enumerate(compiles):
            folder=ev/c['folder'];code=folder/'compile_input.maca';binary=folder/'kernel.mcbin'
            if c.get('source_sha256')!=sha(code) or c.get('binary_sha256')!=sha(binary):
                conflicts.append('compile invocation hash drift '+c['folder'])
            ir=base/'ir'/folder.name; record=extract_elf(binary,ir,tools)
            facts.add('llvm.compilation_command', (ir/'kernel.llvmcmd').read_bytes().decode('utf-8',errors='replace').replace('\x00',' '), ir/'kernel.llvmcmd', {'byte_offset':0}, 'decode_embedded_llvmcmd','static_parse')
            facts.lines('llvm.kernel_definition',ir/'kernel.ll',r'^define.*(?:amdgpu_kernel|mxc_kernel|kernel|main)')
            facts.lines('llvm.math_precision',ir/'kernel.ll',r'\b(?:fadd|fsub|fmul|fdiv|frem|fneg|fcmp|fptrunc|fpext|fptosi|sitofp|fptoui|uitofp)\b|llvm\..*(?:fma|sqrt|exp|log)|bfloat|bf16|__mxc')
            facts.lines('llvm.memory_sync',ir/'kernel.ll',r'\b(?:load|store|alloca|atomicrmw|cmpxchg|fence)\b|barrier|bpermute|shfl')
            symbols=re.findall(r'@([^ (]+)\(', (ir/'kernel.ll').read_text())
            record.update({'input':str(binary.relative_to(base)), 'output_directory':str(ir.relative_to(base)), 'associated_symbols':sorted(set(s for s in symbols if 'kernel' in s or 'main' in s))})
            dump(ir/'extraction.json',record);binary_records.append(record)
            if not record['associated_symbols']: blockers.append('No kernel symbol associated '+c['folder'])
        if not binary_records: blockers.append('No archived compile instances')
        for p in kernels+sorted((ev/'compilation').glob('compile_*/compile_input.maca')):
            facts.lines('source.kernel_definition',p,r'__global__|__launch_bounds__')
            facts.lines('source.math_precision',p,r'\b(?:logf|__logf|sqrtf|rsqrtf|expf|__expf|powf|tanhf|erff|fmaf|fma|fmaxf|fminf)\b|__.*(?:half|bfloat|float|hadd|hmul|hsub|hfma|hdiv|pack)|\b(?:float|half|bfloat16|double)\b.*[+*/<>=-]')
            facts.lines('source.loop_layout',p,r'\bfor\s*\(|#pragma|threadIdx|blockIdx|__shared__|extern.*shared')
            facts.lines('source.memory_sync',p,r'\b[A-Za-z_]\w*\s*\[|syncthreads|barrier|shfl|AllReduce|cp_async|ldmatrix|mma|atomic')
            bounds=[int(x) for x in re.findall(r'__launch_bounds__\s*\(\s*(\d+)',p.read_text())]
            if bounds and actual.get('threads') not in bounds: conflicts.append('threads vs compiled launch_bounds '+str(p.relative_to(base)))
        for p in tirs:
            # ast.parse is syntax-only: T decorators/functions are never imported or executed.
            try: tree=ast.parse(p.read_text());facts.add('tir.syntax_valid',True,p,{'line':1},'ast.parse','static_parse')
            except SyntaxError as e: blockers.append('TIR parse '+str(e));continue
            facts.lines('tir.buffers_shapes_dtypes',p,r'match_buffer|alloc_buffer|sblock_alloc_buffer')
            facts.lines('tir.launch_loop_layout',p,r'thread_binding|T\.(?:parallel|serial|Pipelined|pipelined|unroll)|layout|pragma|pipeline|for ')
            facts.lines('tir.loads_stores_indices',p,r'\[|T\.(?:copy|region|reduce|gemm|sync|evaluate)|broadcast|shuffle|allreduce')
            facts.lines('tir.math_cast',p,r'T\.(?:Cast|cast|exp|log|sqrt|rsqrt|reduce|if_then_else)|\s[+*/-]\s')
        for p in hosts:
            facts.lines('host.parameter_binding',p,r'dtype mismatch|shape\)\[|shape\[|ndim mismatch|TVMFFIAny|kernel_packed|TVMBackendGetFuncFromEnv|\.v_(?:int64|ptr)')
        cache=Path(environment.get('environment',{}).get('TILELANG_CACHE_DIR','/nonexistent'))
        # Match both device AND host bytes, scoped strictly to environment-recorded cache.
        for j,p in enumerate(kernels):
            host=p.with_name('generated_host.cpp');matches=[]
            if cache.is_dir():
                for d in sorted(cache.rglob('device_kernel.cu')):
                    h=d.with_name('host_kernel.cu')
                    if sha(d)==sha(p) and h.is_file() and sha(h)==sha(host): matches.append(d.parent)
            association={'generated_kernel':str(p.relative_to(base)),'sha256':sha(p),'host_sha256':sha(host),'cache_scope':str(cache),'matches':[],'method':'exact device_kernel and host_kernel byte hashes; no executable load/pickle deserialize'}
            if not matches: diagnostics.append({'kind':'unknown','topic':'cache association','kernel':str(p.relative_to(base))})
            for k,d in enumerate(matches):
                files=[]
                for n in ['device_kernel.cu','host_kernel.cu','executable.so','params.pkl']:
                    if (d/n).exists():
                        q=archive_file(d/n,base/'cache_evidence'/f'jit_{j:02}_{k:02}'/n,base,mappings);files.append(str(q.relative_to(base)))
                    else: diagnostics.append({'kind':'missing','topic':'matched cache member','path':str(d/n)})
                association['matches'].append({'original':str(d),'local_files':files,'scope':'paired cache entry; binary identity of embedded mcbin not assumed'})
            associations.append(association)
        # Source/worker provenance hashes retain disagreement rather than substituting checkout.
        for name,expected in read(ev/'source_hashes.json').items():
            p=ev/'source'/name
            if not p.exists(): diagnostics.append({'kind':'unknown','topic':'frozen source missing','path':name,'recorded_sha256':expected})
            elif sha(p)!=expected: conflicts.append('frozen source hash drift '+name)
        worker=ev/'worker_snapshot.py'
        if worker.exists():
            expected=environment.get('worker_sha256');observed=sha(worker)
            facts.add('worker.recorded_vs_snapshot',{'recorded':expected,'observed':observed},worker,{'line':1},'sha256_compare','conflict' if expected!=observed else 'static_parse')
            if expected!=observed: conflicts.append('worker snapshot differs from environment recorded hash')
        if row['case']=='133_pointwise_conv2d_s2_d2':
            facts.lines('special133.no_bias_branch',worker,r'bias.*False|None.*bias|bias.*None')
            facts.add('special133.bias_binding',read(ev/'invocation.json').get('forward_arguments'),ev/'invocation.json','/forward_arguments','json_pointer','direct_record',note='Saved invocation/input metadata determines bias presence; new no-bias worker branch is a snapshot provenance difference, not a hash match')
            facts.add('special133.bias_input_present',any(t.get('name')=='bias' for t in inp.get('tensors',[])),ev/'inputs.json','/tensors','json_array_search','static_parse')
        # Actual kernel implementation + precision path + compiler features, not operator name alone.
        math_tokens=sorted(set(re.findall(r'\b(?:__\w*(?:half|bfloat|float|hadd|hmul|hsub|hfma|hdiv|pack)\w*|logf|__logf|sqrtf|rsqrtf|expf|__expf|powf|tanhf|erff|fmaf)\b','\n'.join(p.read_text() for p in kernels))))
        configs=[k.get('config',{}) for k in resolved]
        features={'kernels':[k.get('class') for k in resolved], 'configs':configs,'dtype_path':sorted(set(t.get('actual_dtype',t.get('dtype','unknown')) for t in inp.get('tensors',[]))), 'math_tokens':math_tokens,'jit_target':[x.get('target') for x in read(ev/'jit_invocations.json')], 'compiled_instances':len(binary_records),'generated_source_hashes':[sha(p) for p in kernels],'tir_hashes':[sha(p) for p in tirs],'llvmcmd_hashes':[x['outputs']['kernel.llvmcmd'] for x in binary_records]}
        features['implementation_key']=hashlib.sha256(json.dumps(features,sort_keys=True).encode()).hexdigest()[:20]
        features['review_status']='static_candidate_only; mathematical completeness and TS cost support unreviewed'
        facts.unknown('final_ISA_fusion_cache_schedule','Embedded LLVM is not final ISA; source/IR operations do not prove hardware instruction fusion, transactions or scheduling')
        facts.unknown('occupancy_residency','No inference from registers and threads; independent occupancy/model review required')
        facts.unknown('historical_header_toolchain_hashes','Include strings/llvmcmd/debug paths recorded; unarchived historical template/header/toolchain bytes not supplied by current checkout')
        facts.unknown('complete_math_and_rounding_proof','Lexical math/cast and IR sites extracted; full path-sensitive semantics, instruction counts and parameter-to-SSA binding require adapter review')
        if not math_tokens: diagnostics.append({'kind':'unknown','topic':'named math/cast recognizer','reason':'No recognized named intrinsic; source arithmetic/TIR/IR remain evidence, no guessed default math'})
        if not tirs or not kernels: blockers.append('Missing generated TIR or kernel')
        for x in blockers: diagnostics.append({'kind':'blocked','topic':x})
        for x in conflicts: diagnostics.append({'kind':'conflict','topic':x})
        dump(base/'static_facts.json',{'schema':SCHEMA,'facts':facts.items,'not_TS_support_certification':True})
        dump(base/'classification.json',features);dump(base/'cache_associations.json',associations)
        dump(base/'binary_index.json',binary_records);dump(base/'diagnostics.json',diagnostics)
        dump(base/'artifact_locations.json',mappings)
        summary={'facts':len(facts.items),'unknown_facts':sum(f['kind']=='unknown' for f in facts.items),'planning_differences':diffs,'conflicts':conflicts,'blockers':blockers,'diagnostic_unknowns':sum(x['kind']=='unknown' for x in diagnostics),'ir_instances':len(binary_records),'cache_matched_jits':sum(bool(a['matches']) for a in associations),'jit_instances':len(kernels)}
        state='blocked' if blockers else 'extracted_with_conflict' if conflicts else 'extracted'
        dump(base/'extraction_summary.json',summary)
        dump(base/'run_state.json',{'state':state,'run_id':rid,'target_timing_read':False,'program_built':False})
        manifest={str(p.relative_to(base)):sha(p) for p in sorted(base.rglob('*')) if p.is_file()}
        dump(base/'artifact_manifest.json',manifest)
        return {**row,'archive':str(base.relative_to(output)),'extraction_status':state,'summary':summary,'implementation':features,'evidence_complete':not blockers,'program_review':'not_started'}
    except Exception as e:
        dump(base/'run_state.json',{'state':'failed','run_id':rid,'error':repr(e)})
        return {**row,'archive':str(base.relative_to(output)), 'extraction_status':'failed','error':repr(e),'program_review':'not_started'}

def inventory(args):
    dest=args.output_root/'runs'/args.run_id;dest.mkdir(parents=True,exist_ok=True)
    target=dest/'inventory.json'
    if target.exists(): raise FileExistsError('Inventory already exists for this run')
    rows=parse_report(args.measurement_root/REPORT)
    dump(target,{'schema':SCHEMA,'run_id':args.run_id,'report':str(args.measurement_root/REPORT),'report_sha256':sha(args.measurement_root/REPORT),'report_columns_used':['case','operator','dtype','status','evidence_link'],'cases':rows,'counts':{'total':380,'candidates':378,'excluded':2}})
    return {'inventory':str(target),'counts':{'total':380,'candidates':378,'excluded':2}}

def extract(args):
    run=args.output_root/'runs'/args.run_id;inv=read(run/'inventory.json')
    if (run/'extracted_index.json').exists(): raise FileExistsError('Extraction already attempted for run; choose new run ID')
    tools=tool_versions();dump(run/'extraction_tools.json',tools)
    rows=[]
    for i,r in enumerate(inv['cases']):
        rows.append(extract_case(r,args.measurement_root,args.output_root,args.run_id,tools))
        if (i+1)%40==0: print(json.dumps({'processed':i+1,'total':380}),flush=True)
    result={'schema':SCHEMA,'run_id':args.run_id,'cases':rows,'counts':dict(Counter(r['extraction_status'] for r in rows))}
    dump(run/'extracted_index.json',result);return result['counts']

def audit(args,root):
    run=args.output_root/'runs'/args.run_id;idx=read(run/'extracted_index.json')
    matrix_specs=[
      ('address_map','gap','contract.py',r'must be Projection','TileAccess only accepts Projection; arbitrary floor/modulo/partial overlap needs expression review; cache AffineIndexMap is not automatically Program support.'),
      ('broadcast','adaptation_candidate','builder.py',r'class TensorSlice','Axis picks/whole slices/tiled axes exist. Preserve physical identity and actual launch; cyclic/partial CTA footprints need expression validation.'),
      ('loops_pipeline','official_support','builder.py',r'def loop\(','Loop/stage IR available. Actual lowered pipeline/rasterization/async overlap still requires per-implementation mapping.'),
      ('reduction','expression_validation_required','builder.py',r'def reduce\(','Reduction semantics exist. Separate local math, interlane communication, shared transfers and barriers; no automatic MACA cost validation.'),
      ('synchronization','cost_gap','generic_oracle.py',r'sync_zero_service','Sync service is empty and latency falls back to zero. No acceptance of hardware zero; matched independent evidence/explicit later decision required.'),
      ('auto_residency','cost_gap','analysis.py',r'conservative_auto_fallback','Auto is 1 CTA/SM fallback; registers/threads/shared memory do not derive residency.'),
      ('threads','cost_gap','contract.py',r'threads:','Launch stores/validates threads; GenericOracle compute prices aggregate work, utilization, SMs and residency, not thread layout or num_per_thread.'),
      ('cuda_units','official_support','generic_oracle.py',r'capacity = capacity / CUDA_FLOPS_PER_INSTRUCTION','CUDA instruction demand: add/mul/FMA one issue each; capacity is FMA-peak FLOP/s /2. Semantic FLOPs differ; scalar capacity needs explicit unit admission.'),
      ('sfu_units','adaptation_candidate','builder.py',r'cuda_instruction.*sfu|else "%s_op"','SFU work uses sfu_op/function evaluations, not CUDA FLOP/s. Math implementation/dtype and cast costs must match independent capacity.'),
      ('traffic','cost_gap','generic_oracle.py',r'global access has no traffic','Global traffic must be declared/modeled; logical bytes do not prove MACA transactions, coalescing, cache reuse or vector packing.'),
      ('shared_memory','cost_gap','generic_oracle.py',r'on_chip_endpoints','Shared moves have generic endpoint bandwidth/ldst proxy; bank conflicts and collective schedule need independent support.'),
      ('snapshot','official_support','snapshot.py',r'def program_to_snapshot','Official snapshot serialization exists; no case Program constructed this stage.'),
      ('options_context','official_support','options.py',r'class Options','Read-only defaults/schema. No Options/Context or capacities chosen for formal cases this stage.'),
      ('maca_tensor_path','expression_validation_required','builder.py',r'def gemm\(','GEMM primitives exist; MACA MMA/bpermute/half2/BF16 pack/rounding and pipeline differ from CUDA-oriented examples; review actual IR and units.'),
    ]
    proot=root/'tilesight/modeling/program';matrix=[]
    for topic,status,file,pat,note in matrix_specs:
        p=proot/file
        if not p.exists():
            candidates=[x for x in proot.glob('*.py') if re.search(pat,x.read_text())]
            if not candidates: raise ValueError('Audit anchor missing '+topic)
            p=candidates[0]
        lines=[i for i,s in enumerate(p.read_text().splitlines(),1) if re.search(pat,s)]
        if not lines: raise ValueError('Audit source pattern missing '+topic)
        matrix.append({'topic':topic,'status':status,'source':str(p.relative_to(root)),'lines':lines,'sha256':sha(p),'finding':note,'case_support':'not_certified'})
    groups=defaultdict(list)
    for r in idx['cases']:
        if r['admission']=='candidate' and 'implementation' in r:groups[r['implementation']['implementation_key']].append(r)
    classes=[]
    for key,rows in groups.items():
        f=rows[0]['implementation'];tokens=' '.join(f['math_tokens']);kn=' '.join(str(k) for k in f['kernels']).lower()
        if any(t in kn for t in ['gemm','conv','bmm','gemv']): advice='Review MMA/tensor path, epilogue precision, layout/work axes and pipeline; no automatic CUDA template admission.'
        elif any(t in kn for t in ['norm','reduce','softmax','pool','scan']): advice='Review exact local reduction/math, shared/interlane exchange and synchronization costs; check cyclic/broadcast identity.'
        else: advice='Review source/TIR/IR scalar or vector expression and casts, actual index mapping, traffic and issue units; identify unsupported intrinsic costs.'
        classes.append({'key':key,'implementation':f,'cases':[r['case'] for r in rows],'recommendation':advice,'formal_support':False})
    counts=idx['counts'];summaries=[r['summary'] for r in idx['cases'] if 'summary' in r]
    stats={'total':380,'candidates':378,'excluded':2,'statuses':counts,'with_unknown_facts':sum(s['unknown_facts']>0 for s in summaries),'with_conflicts':sum(bool(s['conflicts']) for s in summaries),'with_planning_differences':sum(bool(s['planning_differences']) for s in summaries),'blocked_cases':sum(bool(s['blockers']) for s in summaries),'ir_instances':sum(s['ir_instances'] for s in summaries),'facts':sum(s['facts'] for s in summaries),'classification_groups':len(classes),'cache_matched_jits':sum(s['cache_matched_jits'] for s in summaries),'jit_instances':sum(s['jit_instances'] for s in summaries)}
    dump(run/'interface_matrix.json',matrix);dump(run/'implementation_classes.json',classes);dump(run/'statistics.json',stats)
    text='# 第一阶段静态证据报告\n\nrun_id: `'+args.run_id+'`。仅静态证据，不是预测或模型支持认证。\n\n统计：\n\n```json\n'+json.dumps(stats,ensure_ascii=False,indent=2)+'\n```\n\n'
    text+='380行仅从指定报告的标识/状态/链接选取，95硬编码修复路径，2个FP8排除。37800样本/31143文件核查仅引用既有交接；本轮没有重做样本核查。未读取result或活动/样本文件。初次人工布局检查曾将报告表格头部（含时延列）输出到工具日志，属隔离偏差；没有据此选择配置或做比较。自动工具仅访问白名单列。\n\n'
    text+='事实见各case runs/'+args.run_id+'/static_facts.json，每条含值、类别、来源位置/hash/方法；原科学JSON保留字节，artifact_locations记录迁移。已提取输入shape/dtype/stride/分布/种子、实际kernel/config、资源记录、source/TIR/IR math/cast/索引/循环/共享/同步和host ABI片段。纯静态词法/AST解析不等于完整语义图或动态计数；未识别项明确unknown。LLVM不是最终ISA。\n\n'
    text+='缓存仅从environment记录路径搜索，device与host两者hash完全一致才复制同目录so/pkl；只证明缓存条目配对，不宣称so内mcbin身份已证明。未加载so/反序列化pickle。编译依赖可记录include/flags/debug paths；缺少历史header/toolchain hash继续unknown，不用当前checkout补造历史事实。\n\n'
    text+='接口/成本矩阵：\n\n|主题|静态结论|后续审核|\n|---|---|---|\n'
    text+=''.join('|'+m['topic']+'|'+m['status']+'|'+m['finding']+'|\n' for m in matrix)
    text+='\n第二阶段由主对话决定：按implementation_classes逐组选择适配顺序；是否要求完整路径敏感math/参数到SSA审核；广播/cyclic地址表达边界；reduction/shuffle/barrier/shared成本证据；auto residency及threads布局缺口处理；CUDA/SFU/转换的独立吞吐单位；133快照差异接受范围。当前全部Program审核not_started。不可用零成本、目标override或换kernel绕过缺口。\n\n未执行：正式Program构建、TS analyze、预测、Perfetto、误差比较、GPU、编译、微基准；最终ISA、真实驻留数、历史依赖完整复原和运行时计数验证均未执行。\n'
    (run/'REPORT.md').write_text(text)
    return stats

def verify_case(base,rid):
    state=read(base/'run_state.json')
    if state['run_id']!=rid: raise ValueError('Wrong run id')
    if state['state']=='excluded':
        if list(base.glob('*prediction*')) or (base/'static_facts.json').exists():raise ValueError('Excluded case generated model evidence')
        return 0
    if state['state'] not in ('extracted','extracted_with_conflict'): raise ValueError('Not successful current-run evidence '+str(base))
    manifest=read(base/'artifact_manifest.json'); hashes={}
    for name,digest in manifest.items():
        hashes[name]=sha(local(base,name))
        if hashes[name]!=digest:raise ValueError('Artifact hash drift '+name)
    for e in read(base/'artifact_locations.json'):
        if sha(local(base,e['local']))!=e['sha256']:raise ValueError('Relocation hash drift')
    for f in read(base/'static_facts.json')['facts']:
        if f['kind']=='unknown':
            if f['value'] is not None:raise ValueError('Unknown has a default value')
        elif f['source']:
            if hashes.get(f['source'])!=f['sha256']:raise ValueError('Fact source drift')
        else: raise ValueError('Fact has no provenance')
    if (base/'structured_static.json').exists():
        structured=read(base/'structured_static.json')
        for f in structured['facts']+structured['includes']:
            if hashes.get(f['source'])!=f['sha256']:raise ValueError('Structured fact source drift')
    for b in read(base/'binary_index.json'):
        if sha(local(base,b['input']))!=b['input_sha256']:raise ValueError('Binary association drift')
        for n,h in b['outputs'].items():
            if sha(local(base,b['output_directory'])/n)!=h:raise ValueError('IR drift')
    return len(manifest)

def verify(args,root):
    run=args.output_root/'runs'/args.run_id
    idx=read(run/'extracted_index.json');inv=read(run/'inventory.json')
    if idx['run_id']!=args.run_id or len(idx['cases'])!=380:raise ValueError('Invalid index')
    if {r['case'] for r in idx['cases']}!={r['case'] for r in inv['cases']}:raise ValueError('Inventory identity mismatch')
    total=0
    for r in idx['cases']:
        if r['case']==SPECIAL and r['selected_evidence']!=FIX:raise ValueError('No.95 fixed path')
        if (r['case'] in EXCLUDED)!=(r['admission']=='excluded'):raise ValueError('FP8 exclusion')
        total+=verify_case(local(args.output_root,r['archive']),args.run_id)
    baseline=verify_baseline(root,args.check_original)
    guard_imports(root)
    code={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='package_manifest.json'}
    pm=root/'provenance/package_manifest.json'
    if pm.exists() and read(pm)!=code:raise ValueError('Package file drift')
    dump(pm,code)
    files={str(p.relative_to(args.output_root)):sha(p) for p in sorted(run.rglob('*')) if p.is_file() and p.name not in ('verification.json','run_manifest.json')}
    dump(run/'run_manifest.json',files)
    result={'status':'PASS','run_id':args.run_id,'cases':380,'candidates':378,'excluded':2,'case_artifact_hashes':total,'baseline':baseline,'all_loaded_tilesight_from_copy':True,'original_ts_access_denied':args.deny_original_ts,'timing_samples_reaudit':False,'Program_built':False}
    dump(run/'verification.json',result)
    # Publication occurs strictly after verifying all cases and the code package.
    for row in idx['cases']:
        source=local(args.output_root,row['archive']); target=source.parent.parent
        previous=target/'current_evidence.json'
        if previous.exists():
            old=read(previous)
            if old['run_id']!=args.run_id:
                hist=target/'history'/old['run_id'];hist.mkdir(parents=True,exist_ok=False)
                for name in old['published_files']:
                    p=local(target,name)
                    if p.exists():
                        q=hist/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
        names=[]
        for p in source.rglob('*'):
            if p.is_file():
                name=str(p.relative_to(source));q=local(target,name);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
                if sha(q)!=sha(p):raise ValueError('Publication drift '+name)
                names.append(name)
        dump(previous,{'run_id':args.run_id,'stage':'static_evidence_only','published_files':names,'source_run':str(source.relative_to(args.output_root))})
    dump(args.output_root/'current_evidence_index.json',{'schema':SCHEMA,'run_id':args.run_id,'index':str((run/'extracted_index.json').relative_to(args.output_root)),'index_sha256':sha(run/'extracted_index.json'),'verification':str((run/'verification.json').relative_to(args.output_root)),'stage':'static_evidence_only','prediction_completed':False})
    return result

def main(root):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['inventory','extract','audit','verify','program','analyze','predict','compare','perfetto'])
    p.add_argument('--stage');p.add_argument('--output-root',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--measurement-root',type=Path,default=root.parent/'run/150TestCASES_C500_20261029')
    p.add_argument('--deny-original-ts',action='store_true');p.add_argument('--check-original',action='store_true')
    a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.run_id):p.error('Unsafe run id')
    a.output_root=a.output_root.resolve();a.measurement_root=a.measurement_root.resolve()
    if a.deny_original_ts and a.check_original:p.error('Cannot check original while denying original')
    if a.deny_original_ts:deny_original(root)
    guard_imports(root)
    if a.command not in ('inventory','extract','audit','verify'):p.error('Stage not implemented/authorized: '+a.command)
    if a.command=='audit' and a.stage!='static':p.error('audit requires --stage static')
    if a.command=='verify' and a.stage!='evidence':p.error('verify requires --stage evidence')
    try:
        result={'inventory':lambda:inventory(a),'extract':lambda:extract(a),'audit':lambda:audit(a,root),'verify':lambda:verify(a,root)}[a.command]()
        guard_imports(root);print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    except Exception as e:
        print(json.dumps({'status':'FAIL','run_id':a.run_id,'error':repr(e)},ensure_ascii=False),file=sys.stderr);return 1
