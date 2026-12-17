"""R2 spatial risk tests. Fresh pinned synthetic archives, never GPU/JIT.

Actual static source is independently modified and repinned; unchanged binary
and bitcode are explicitly synthetic conflict fixtures, not new compilations.
"""
import ast,copy,hashlib,json,re,tempfile,unittest
from pathlib import Path
from dataclasses import asdict
import test_m2 as m2
from tilesight.c500_prediction.compiler_frontend.api import read_evidence,extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.evidence import *
from tilesight.c500_prediction.compiler_frontend.parsers.static import maca_model,llvm_module,tir_model,call,name
from tilesight.c500_prediction.compiler_frontend.spatial_value_audit import verify_spatial
from tilesight.c500_prediction.compiler_frontend.maca_value_audit import CParser,CValues
from tilesight.c500_prediction.compiler_frontend.llvm_value_audit import LLVMValues
from tilesight.c500_prediction.compiler_frontend.value_machine import Ptr,cast
from tilesight.c500_prediction.unified_workflow.api import prepare

OLD='y_reg[i] = (a_reg[i] + b_reg[i]);'
def sha(raw):return hashlib.sha256(raw).hexdigest()

def repin(bundle,root,*,cxx=None,llvm=None,tir=None):
    """Correct manifest and compilation/extraction metadata, not hash damage."""
    files=[];requests=[]
    for a in bundle.artifacts:
        logical=a.receipt.logical_path
        if Path(logical).is_absolute():logical='evidence_headers/tilelang/maca/'+a.id+'/'+Path(logical).name
        raw=Path(a.receipt.physical_path).read_bytes()
        if cxx is not None and a.id in ('compile_input','generated'):raw=cxx.encode()
        if tir is not None and a.id=='tir':raw=tir.encode()
        if llvm is not None and a.id=='llvm':raw=llvm.encode()
        if cxx is not None and a.id=='compile_records':
            records=json.loads(raw);joint=[x for x in records if x.get('source_sha256')==bundle.artifact('compile_input').receipt.sha256 and x.get('binary_sha256')==bundle.artifact('binary').receipt.sha256]
            if len(joint)!=1:raise AssertionError('unique original joint compile record required')
            joint[0]['source_sha256']=sha(cxx.encode());raw=(json.dumps(records,indent=2)+'\n').encode()
        if llvm is not None and a.id=='extraction':
            record=json.loads(raw);record['outputs']['kernel.ll']=sha(llvm.encode());raw=(json.dumps(record,indent=2)+'\n').encode()
        dest=root/logical;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw);files.append({'path':logical,'sha256':sha(raw)});requests.append(ArtifactRequest(a.id,a.role,logical))
    manifest=root/'synthetic_manifest.json';manifest.write_text(json.dumps({'files':files},indent=2)+'\n')
    ref=EvidenceRef(bundle.identity,str(root),(str(root),),(ManifestRef(str(manifest),sha(manifest.read_bytes()),str(root)),),(),tuple(requests));return read_evidence(ref),ref

class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(m2.M2Tests,'bundles'):m2.M2Tests.setUpClass()
        cls.b=m2.M2Tests.bundles['001_add_s1_d1'];cls.cxx=cls.b.artifact('compile_input').payload;cls.ll=cls.b.artifact('llvm').payload
    def fresh(self,**changes):
        temp=tempfile.TemporaryDirectory(prefix='c500_spatial_contract_',dir='/tmp');self.addCleanup(temp.cleanup);b,ref=repin(self.b,Path(temp.name),**changes);self.assertEqual(b.status,'ready',b.diagnostics);self.assertEqual(b.artifact('binary').receipt.sha256,self.b.artifact('binary').receipt.sha256);return b
    def reject(self,b):
        f,a,built,p,e,x=prepare(b,FrontendConfig(schema='ts-c500.frontend/2.0'),m2.M2Tests.cfg)
        self.assertNotEqual(a.status,'pass');self.assertIsNone(built);self.assertIsNone(e);self.assertTrue(any('spatial' in d.message.lower() or 'coordinate' in d.message.lower() or 'MACA extra definition' in d.message for d in a.diagnostics),a.diagnostics)
        return a
    def c_change(self,text):return self.fresh(cxx=self.cxx.replace(OLD,text))
    def test_fresh_pinned_thread_value(self):self.reject(self.c_change('y_reg[i] = ((a_reg[i] + b_reg[i]) + ((half_t)((int)threadIdx.x)));'))
    def test_fresh_pinned_CTA_value(self):self.reject(self.c_change('y_reg[i] = ((a_reg[i] + b_reg[i]) + ((half_t)((int)blockIdx.x)));'))
    def test_fresh_pinned_thread_condition(self):self.reject(self.c_change('if (((int)threadIdx.x) == 0) { '+OLD+' } else { y_reg[i] = a_reg[i] - b_reg[i]; }'))
    def test_fresh_pinned_CTA_condition(self):self.reject(self.c_change('if (((int)blockIdx.x) == 0) { '+OLD+' } else { y_reg[i] = a_reg[i] - b_reg[i]; }'))
    def test_high_thread_condition_not_just_thread1_sample(self):self.reject(self.c_change('if (((int)threadIdx.x) == 127) { y_reg[i] = a_reg[i] - b_reg[i]; } else { '+OLD+' }'))
    def test_coordinate_alias_value(self):self.reject(self.c_change('int local_tid = ((int)threadIdx.x); y_reg[i] = a_reg[i] + b_reg[i] + ((half_t)local_tid);'))
    def test_coordinate_local_index_or_output_binding(self):self.reject(self.c_change('y_reg[(i + ((int)threadIdx.x)) % 4] = a_reg[i] + b_reg[i];'))
    def test_coordinate_work_path_requires_evidence_even_when_value_same(self):self.reject(self.c_change('if (((int)threadIdx.x) != 0) { half_t unused = a_reg[i]; } '+OLD))
    def test_coordinate_private_copy_not_global_address_exemption(self):self.reject(self.c_change('y_reg[i] = a_reg[(i + ((int)blockIdx.x)) % 4] + b_reg[i];'))
    def test_unbound_preprocessor_cannot_hide_coordinate_alias(self):
        cxx='#define SPATIAL_VALUE ((int)threadIdx.x)\n'+self.cxx.replace(OLD,'y_reg[i] = a_reg[i] + b_reg[i] + ((half_t)SPATIAL_VALUE);');self.reject(self.fresh(cxx=cxx))
    def tir_enclosing_path(self,header):
        text=self.b.artifact('tir').payload;line=next(x for x in text.splitlines() if 'y_reg[idx] =' in x);indent=line[:len(line)-len(line.lstrip())]
        return self.fresh(tir=text.replace(line,indent+header+'\n    '+line))
    def test_TIR_enclosing_thread_condition(self):self.reject(self.tir_enclosing_path('if tx == 0:'))
    def test_TIR_enclosing_CTA_condition(self):self.reject(self.tir_enclosing_path('if bx == 0:'))
    def test_TIR_high_thread_condition(self):self.reject(self.tir_enclosing_path('if tx != 127:'))
    def test_TIR_extra_serial_work_path(self):self.reject(self.tir_enclosing_path('for extra in T.serial(2):'))
    def test_actual_public_pointer_element_size_must_match(self):
        cxx=self.cxx.replace('const half_t* __restrict__ a','const float* __restrict__ a');b=self.fresh(cxx=cxx);a=audit_evidence(b,extract(b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir,())
        self.assertNotEqual(a.status,'pass');self.assertTrue(any('pointer element type' in d.message for d in a.diagnostics))
    def test_legal_spatial_addresses_across_whole_recorded_domain(self):
        ir=extract(self.b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir;a=audit_evidence(self.b,ir,ir.alignments);self.assertEqual(a.status,'pass');proof=json.loads(next(l.method for l in a.lines if l.id=='spatial_value_domain'));self.assertEqual(proof['domain']['threadIdx.x'],[0,127]);self.assertGreater(proof['domain']['blockIdx.x'][1],1);self.assertTrue(proof['MACA']['all_reads_admitted']);self.assertTrue(proof['LLVM']['public_memory_sites'])
    def test_fresh_legal_affine_C_address_cancellation(self):
        cxx=self.cxx.replace('(((int)threadIdx.x) * 4)','((((int)threadIdx.x) * 4) + (((int)threadIdx.x) * 0))');self.assertNotEqual(cxx,self.cxx);b=self.fresh(cxx=cxx);f,a,built,p,e,x=prepare(b,FrontendConfig(schema='ts-c500.frontend/2.0'),m2.M2Tests.cfg);self.assertEqual((a.status,p.status,x['status']),('pass','pass','pass'))
    def test_native_disjoint_or_address_CSE_is_accepted(self):
        old='add nuw nsw i32 %mul, %mul5';self.assertIn(old,self.ll);b=self.fresh(llvm=self.ll.replace(old,'or disjoint i32 %mul, %mul5'));ir=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir;self.assertEqual(audit_evidence(b,ir,ir.alignments).status,'pass')
    def llvm_value(self,coordinate):
        fn=llvm_module(self.ll,'main_kernel')['reachable'][0];coord=next(i['result'] for i in fn['instructions'] if coordinate in i['callees']);add=next(i for i in fn['instructions'] if i['opcode']=='fadd');id=add['result']
        insert='\n'.join(['%sp_cast = uitofp i32 %'+coord+' to half','%sp_lane0 = insertelement <2 x half> poison, half %sp_cast, i64 0','%sp_lanes = insertelement <2 x half> %sp_lane0, half %sp_cast, i64 1','%sp_value = fadd contract <2 x half> %'+id+', %sp_lanes'])
        text=self.ll.replace(add['text'],add['text']+'\n'+insert,1);return text.replace('store <2 x half> %'+id+',','store <2 x half> %sp_value,',1)
    def test_LLVM_thread_value_fresh_ready_workflow_blocked(self):self.reject(self.fresh(llvm=self.llvm_value('llvm.mxc.thread.id.x')))
    def test_LLVM_CTA_value_fresh_ready_workflow_blocked(self):self.reject(self.fresh(llvm=self.llvm_value('llvm.mxc.block.id.x')))
    def test_LLVM_coordinate_predicate_all_paths(self):
        fn=llvm_module(self.ll,'main_kernel')['reachable'][0];store=next(i for i in fn['instructions'] if i['opcode']=='store');tid=next(i['result'] for i in fn['instructions'] if 'llvm.mxc.thread.id.x' in i['callees'])
        fragment='%sp_pred = icmp eq i32 %'+tid+', 0\nbr i1 %sp_pred, label %sp_yes, label %sp_no\nsp_yes:\n'+store['text']+'\nbr label %sp_join\nsp_no:\n'+store['text']+'\nbr label %sp_join\nsp_join:'
        self.reject(self.fresh(llvm=self.ll.replace(store['text'],fragment,1)))
    def test_LLVM_coordinate_spill_cannot_reset_taint(self):
        fn=llvm_module(self.ll,'main_kernel')['reachable'][0];tid=next(i['result'] for i in fn['instructions'] if 'llvm.mxc.thread.id.x' in i['callees']);ret=next(i for i in fn['instructions'] if i['opcode']=='ret')
        insert='%sp_alloc = alloca i32, align 4, addrspace(5)\nstore i32 %'+tid+', ptr addrspace(5) %sp_alloc, align 4\n'+ret['text'];lines=self.ll.splitlines(True);lines[ret['line']-1]=insert+'\n';self.reject(self.fresh(llvm=''.join(lines)))
    def test_CPU_thread1_and_CTA1_witness_distinguishes_source(self):
        class PositionC(CValues):
            def expr(self,n):
                if n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')):return cast(1,'i32')
                return super().expr(n)
        class PositionLLVM(LLVMValues):
            def intrinsic(self,ident,fn,args,dt):return cast(1,dt) if fn in ('llvm.mxc.thread.id.x','llvm.mxc.block.id.x') else super().intrinsic(ident,fn,args,dt)
        m=maca_model(self.cxx);fn=llvm_module(self.ll,m['symbol'])['reachable'][0];public=[('a','half',[1.]*520),('b','half',[2.]*520),('y','half',[None]*520)];address=Ptr('y',(512+4)*2,'half')
        original=PositionC(CParser(self.cxx,m['symbol']).tree,m['parameters'],public).run();native=PositionLLVM(fn,public).run();changed=self.cxx.replace(OLD,'y_reg[i] = a_reg[i] + b_reg[i] + ((half_t)((int)threadIdx.x)) + ((half_t)((int)blockIdx.x));');bad=PositionC(CParser(changed,m['symbol']).tree,m['parameters'],public).run()
        self.assertEqual((original.mem.load(address).data,native.mem.load(address).data,bad.mem.load(address).data),(3.,3.,5.))
    def test_M1_cooperative_math_not_misclassified_as_invariant(self):
        import test_m1 as ref
        from unittest.mock import patch
        if not hasattr(ref.M1Tests,'irs'):ref.M1Tests.setUpClass()
        with patch('tilesight.c500_prediction.compiler_frontend.spatial_value_audit.verify_spatial',side_effect=AssertionError('not a register domain')):
            for i in (1,2):self.assertEqual(audit_evidence(ref.M1Tests.bundles[i],ref.M1Tests.irs[i],ref.M1Tests.irs[i].alignments).status,'pass')
