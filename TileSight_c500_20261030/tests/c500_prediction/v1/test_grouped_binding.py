"""Real Grouped gate/native ownership/cache contracts, no analyze or GPU."""
import copy,importlib.util,json,math
from pathlib import Path
from functools import lru_cache
from dataclasses import replace,asdict
import unittest
from tilesight import program_to_snapshot
from tilesight.modeling.program.contract import Loop,Sequence,Load,WorkUnits,WorkRun,WorkGroup
from tilesight.c500_prediction.execution_ir.schema import decode
from tilesight.c500_prediction.compiler_frontend.evidence import EvidenceRef,EvidenceIdentity,ManifestRef,LocationRef,ArtifactRequest
from tilesight.c500_prediction.compiler_frontend.reader import read_evidence
from tilesight.c500_prediction.compiler_frontend.grouped_binding import make_plan
from tilesight.c500_prediction.compiler_frontend.grouped_binding_audit import audit_sources,audit_program
from tilesight.c500_prediction.program_builder.grouped_binding import export_bound_program
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
from tilesight.c500_prediction.unified_workflow.api import check_export
R=Path('/data/c500/c500_learning');E=R/'run/150Test_TS_predict_20261030'
def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
@lru_cache(None)
def fixture(dtype):
    case='117_grouped_gemm_s1_d'+str(dtype);b=E/'117_grouped_gemm'/case;s=json.loads((b/'prediction_current/local_evidence_selection.json').read_text());b=b/'prediction_current'
    ref=EvidenceRef(EvidenceIdentity(s['case'],s['selected_evidence'],None,s['admission']),str(b),(str(b),),
        (ManifestRef(str(b/s['manifest']),s['manifest_sha256'],str(b)),),(LocationRef(str(b/s['locations']),s['locations_sha256'],str(b)),),tuple(ArtifactRequest(**a)for a in s['artifact_requests']))
    bundle=read_evidence(ref);assert bundle.status=='ready';ir=decode(json.loads((b/'execution_ir.json').read_text()))
    source=R/'run/150TestCASES_C500_20261029/117_grouped_gemm'/case/'case.json';raw=json.loads(source.read_text());sha=__import__('hashlib').sha256(source.read_bytes()).hexdigest()
    old=module(b/'program.py','old_'+case).build_program();plan=make_plan(bundle,ir,raw,sha);variants=[]
    for cache in(False,True):
        export=export_bound_program((b/'program.py').read_text(),plan,cache);ns={};exec(compile(export,'<grouped_export>','exec'),ns);variants.append((export,ns['build_program']()))
    return b,bundle,ir,raw,sha,old,plan,variants
def mutate(p,fn):
    def visit(n):
        n=fn(n)
        if isinstance(n,Sequence):return replace(n,children=tuple(visit(c)for c in n.children))
        if isinstance(n,Loop):return replace(n,body=visit(n.body),prologue=visit(n.prologue),epilogue=visit(n.epilogue))
        return n
    return replace(p,launches=(replace(p.launches[0],body=visit(p.launches[0].body)),))
def counts(p):
    launch=p.launches[0];units=launch.effective_work_units();groupcounts=units.group_counts();result={}
    loops={n.loop_id:n for _,n in __import__('tilesight.modeling.program.contract',fromlist=['walk_loops']).walk_loops(launch.body)}
    for site in p.op_sites():
        result[site.op.op_id]=sum(groupcounts[g]*math.prod(launch.bound_trip_count(loops[i],v)for i in site.loop_ids)for g,v in units.groups)
    return result
class GroupedBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=Path(__import__('tilesight').__file__).resolve().parents[1];cls.arch,_=module(t/'tools/c500_profile.py','grouped_test_arch').load_c500()
    def test_01_actual_source_and_all_four_program_exports(self):
        for dtype in(1,2):
            b,bundle,ir,raw,sha,old,p,variants=fixture(dtype)
            self.assertEqual(audit_sources(bundle,ir,p,raw,sha)['status'],'pass')
            for cache,(source,new)in zip((False,True),variants):
                self.assertEqual(audit_program(old,new,p,cache)['status'],'pass');self.assertEqual(check_export(source,new)['status'],'pass')
    def test_02_all_CTA_prefix_and_three_unconditional_barriers(self):
        for dtype in(1,2):
            for source,new in fixture(dtype)[-1]:
                c=counts(new);self.assertEqual(c['read_prefix_size'],1536*16)
                for ident in('prefix_initial_ready','prefix_ready','group_search_complete','active_gate_native'):self.assertEqual(c[ident],1536)
                self.assertEqual(c['read_search_prefix'],1024*4);self.assertEqual(c['search_native_work'],1024)
    def test_03_matrix_work_and_padding_paths(self):
        for dtype in(1,2):
            *_,p,variants=fixture(dtype)
            for source,new in variants:
                c=counts(new);self.assertEqual((c['matrix']+c['matrix_1'])*2*128*128*16,137438953472)
                self.assertEqual(c['store_output']*32768,4096*4096*2)
                for ident in p['false_ops']:self.assertEqual(c[ident],0)
    def test_04_cache_toggle_changes_only_global_traffic_policy(self):
        for dtype in(1,2):
            *_,p,variants=fixture(dtype);a,c=configuration(variants[0][1],self.arch);b,d=configuration(variants[1][1],self.arch)
            self.assertEqual(replace(b,cache='none'),a);self.assertEqual(c.latency_table,d.latency_table);self.assertEqual(len(c.traffic_assumptions)-len(d.traffic_assumptions),8)
    def badplan(self,fn):
        _,bundle,ir,raw,sha,_,p,_=fixture(1);p=copy.deepcopy(p);fn(p)
        with self.assertRaises(ValueError):audit_sources(bundle,ir,p,raw,sha)
    def test_05_wrong_active_count(self):self.badplan(lambda p:p.update(active_CTAs=1536))
    def test_06_wrong_CTA_expert_order(self):self.badplan(lambda p:p['logical_order'].__setitem__(0,[1,0,0]))
    def test_07_wrong_metadata_word_tensor(self):self.badplan(lambda p:p['accesses']['load_group_size'].update(tensor='batch_offsets'))
    def test_08_prefix_allocation_is_unique_word(self):self.badplan(lambda p:p['accesses']['read_prefix_size'].update(allocation_bytes=512))
    def test_09_lane_issued_bytes_not_silently_dropped(self):self.badplan(lambda p:p['accesses']['load_group_offset'].update(transaction_bytes=4))
    def test_10_B_phase_keys_must_not_alias(self):self.badplan(lambda p:p['accesses']['prefetch_B_next'].update(work_axes=['expert','n']))
    def test_11_A_expert_and_local_M_are_required(self):self.badplan(lambda p:p['accesses']['load_A_0'].update(work_axes=['m','pipeline_main_loop']))
    def test_12_native_gate_not_added_or_removed(self):self.badplan(lambda p:p['native_gate_split'][2].update(common_count_per_CTA=256))
    def test_13_false_path_coverage_complete(self):self.badplan(lambda p:p['false_ops'].pop())
    def test_14_other_group_sizes_rejected(self):
        _,b,ir,raw,sha,_,_,_=fixture(1);r=copy.deepcopy(raw);r['semantic_parameters']['batch_sizes_values'][0]=129
        with self.assertRaises(ValueError):make_plan(b,ir,r,sha)
    def test_15_zero_padding_must_be_zero_trip(self):
        *_,old,p,variants=fixture(1);new=mutate(variants[0][1],lambda n:replace(n,trip_count=1)if isinstance(n,Loop)and n.loop_id.startswith('source_false_')else n)
        with self.assertRaises(ValueError):audit_program(old,new,p,False)
    def test_16_do_not_gate_unconditional_prefix_barrier(self):
        *_,old,p,variants=fixture(1);new=variants[0][1];launch=new.launches[0];units=WorkUnits((('active',WorkGroup((('source_search_gate',1),('source_matrix_gate',1)))),('inactive',WorkGroup((('source_search_gate',1),('source_matrix_gate',1))))),(WorkRun('active',1024),WorkRun('inactive',512)))
        bad=replace(new,launches=(replace(launch,work_units=units),))
        with self.assertRaises(ValueError):audit_program(old,bad,p,False)
    def test_17_no_unregistered_shared_byte_tuning(self):
        *_,old,p,variants=fixture(1);new=mutate(variants[0][1],lambda n:replace(n,bytes=n.bytes/2)if isinstance(n,Load)and n.source=='smem'else n)
        with self.assertRaises(ValueError):audit_program(old,new,p,False)
    def test_18_metadata_same_physical_batch_sizes_identity(self):
        *_,p,variants=fixture(1);new=variants[1][1];ops={s.op.op_id:s.op for s in new.op_sites()};self.assertEqual(ops['read_prefix_size'].access.tensor,ops['load_group_size'].access.tensor)
        self.assertEqual(ops['read_prefix_size'].access.payload_bytes,4);self.assertEqual(ops['read_prefix_size'].access.executed_bytes,512)
if __name__=='__main__':unittest.main()
