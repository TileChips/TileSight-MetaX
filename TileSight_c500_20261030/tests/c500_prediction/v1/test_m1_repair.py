"""M1 repair: controller blind spots and source-derived structural mutations.

All mutations start with actual archived evidence. Numerical fixtures are
independent bounded synthetic inputs, never restored target payloads/timings.
"""
import json,unittest
from dataclasses import replace
from pathlib import Path
import test_m1 as refs
from tilesight.c500_prediction.compiler_frontend.api import audit_evidence,extract,FrontendConfig
from tilesight.c500_prediction.execution_ir.schema import Expr,Unknown
from tilesight.c500_prediction.execution_ir.validation import validate_ir
from tilesight.c500_prediction.program_builder.api import build,audit_program,BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY,RULES
from tilesight.modeling.program.contract import Compute,Loop,Sequence

class RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(refs.M1Tests,'irs'):refs.M1Tests.setUpClass()
        cls.irs=refs.M1Tests.irs;cls.bundles=refs.M1Tests.bundles
    def mutate(self,i,key,**fields):
        return replace(self.irs[i],nodes=tuple(replace(n,**fields) if n.id==key else n for n in self.irs[i].nodes))
    def reject(self,i,ir):
        validate_ir(ir);self.assertNotEqual(audit_evidence(self.bundles[i],ir,ir.alignments).status,'pass')
    def buffer(self,**fields):
        return replace(self.irs[0],buffers=tuple(replace(b,**fields) if b.id=='a' else b for b in self.irs[0].buffers))
    def count(self,i,key,amount=None,domains=None):
        n=next(n for n in self.irs[i].nodes if n.id==key);w=n.work
        return self.mutate(i,key,work=replace(w,per_invocation=Expr('const','i64',value=amount) if amount is not None else w.per_invocation,domains=domains if domains is not None else w.domains))
    def program_mutation(self,key,fn,extra=False,index=0):
        built=build(self.irs[index],BuildConfig(projection_rules=RULES,cost_policy_version=POLICY))
        def visit(n):
            if isinstance(n,Sequence):
                children=tuple(visit(c) for c in n.children)
                if extra and n is built.program.launches[0].body:children+= (fn(next(s.op for s in built.program.op_sites() if s.op.op_id==key)),)
                return replace(n,children=children)
            if isinstance(n,Loop):return replace(n,body=visit(n.body))
            return fn(n) if not extra and getattr(n,'op_id',None)==key else n
        p=replace(built.program,launches=tuple(replace(l,body=visit(l.body)) for l in built.program.launches))
        self.assertNotEqual(audit_program(self.irs[index],replace(built,program=p)).status,'pass')
    def test_A1_wrong_public_alias(self):self.reject(0,self.buffer(alias_of='public_other'))
    def test_A2_wrong_view_shape(self):self.reject(0,self.buffer(shape=(Expr('const','i64',value=1),)))
    def test_A3_wrong_view_stride(self):self.reject(0,self.buffer(strides=(Expr('const','i64',value=2),)))
    def test_A4_wrong_private_copy_destination(self):
        n=next(n for n in self.irs[0].nodes if n.id=='load_a');a=replace(n.destination_address,indices=(Expr('const','i64',value=1),),byte_offset=Expr('const','i64',value=2));self.reject(0,self.mutate(0,n.id,destination_address=a))
    def test_B1_actual_memory_space(self):self.program_mutation('load_a',lambda n:replace(n,source='smem'))
    def test_B2_actual_memory_engine(self):self.program_mutation('load_a',lambda n:replace(n,engine='tma'))
    def test_B3_unmapped_compute(self):self.program_mutation('scalar_add',lambda n:replace(n,op_id='extra_compute'),True)
    def test_B4_wrong_destination_metadata(self):
        self.program_mutation('load_a',lambda n:replace(n,metadata={**dict(n.metadata),'destination_address':'{"wrong":true}'}))
    def test_scan_prefix_copy_slot(self):
        n=next(n for n in self.irs[1].nodes if n.id=='prefix_copy');self.reject(1,self.mutate(1,n.id,destination_address=replace(n.destination_address,indices=(Expr('const','i64',value=0),),byte_offset=Expr('const','i64',value=0))))
    def test_scan_prefix_count(self):self.reject(1,self.count(1,'prefix_update',2))
    def test_scan_duplicate_threads(self):self.reject(1,self.count(1,'prefix_copy',domains=('tiles','prefix')))
    def test_scan_private_read_bytes(self):self.reject(1,self.count(1,'shared_to_private',2))
    def test_scan_leader_guard(self):
        n=next(n for n in self.irs[1].nodes if n.id=='thread0_output');self.reject(1,self.mutate(1,n.id,condition=replace(n.condition,op='ne')))
    def test_scan_support_slice_removed(self):
        n=next(n for n in self.irs[1].nodes if n.native_support);self.reject(1,self.mutate(1,n.id,native_support=replace(n.native_support,instruction_ids=n.native_support.instruction_ids[:-1])))
    def test_scan_tile_carry_removed(self):self.reject(1,replace(self.irs[1],dependencies=tuple(d for d in self.irs[1].dependencies if d.id!='tile_recurrence')))
    def test_arg_workspace_xor(self):
        n=next(n for n in self.irs[2].nodes if n.id=='workspace_peer_load');a=n.address;index=replace(a.indices[0],args=(a.indices[0].args[0],Expr('const','i64',value=32)));offset=Expr('mul','i64',(index,Expr('const','i64',value=4)));self.reject(2,self.mutate(2,n.id,address=replace(a,indices=(index,),byte_offset=offset)))
    def test_arg_dpp_control(self):
        n=next(n for n in self.irs[2].nodes if n.id=='exchange_3');self.reject(2,self.mutate(2,n.id,exchange=replace(n.exchange,control=0x114)))
    def test_arg_workspace_read_count(self):self.reject(2,self.count(2,'workspace_peer_load',8))
    def test_arg_repeated_shared_read(self):self.reject(2,self.count(2,'read_sanitize',domains=('sanitize_groups',)))
    def test_arg_search_load_actual_not_known(self):
        n=next(n for n in self.irs[2].nodes if n.id=='nan_search_load');self.reject(2,self.mutate(2,n.id,work=replace(n.work,actual_executions=Expr('const','i64',value=4096))))
    def test_arg_search_condition_wrong(self):
        n=next(n for n in self.irs[2].nodes if n.id=='match_search_compare');self.reject(2,self.mutate(2,n.id,expression=replace(n.expression,op='ne')))
    def test_arg_native_max_work(self):self.reject(2,self.count(2,'helper_crosswarp_max',2))
    def test_matrix_no_logical_read_dedup(self):self.reject(3,self.count(3,'shared_fragment_b',domains=('k_tiles','mma_k','threads')))
    def test_matrix_A_byte_width(self):self.reject(3,self.count(3,'shared_fragment_a',4))
    def test_matrix_K_extent(self):self.reject(3,replace(self.irs[3],domains=tuple(replace(d,extent=Expr('const','i64',value=100)) if d.id=='k_tiles' else d for d in self.irs[3].domains)))
    def test_matrix_subk_wrong(self):
        n=next(n for n in self.irs[3].nodes if n.matrix);self.reject(3,self.mutate(3,n.id,matrix=replace(n.matrix,k=32)))
    def test_matrix_inner_carry_removed(self):self.reject(3,replace(self.irs[3],dependencies=tuple(d for d in self.irs[3].dependencies if d.loop!='mma_k_loop')))
    def test_matrix_actual_engine_mutation(self):self.program_mutation('matrix_contract',lambda n:replace(n,engine='cuda'),index=3)
    def test_positive_register_copy_projection(self):
        b=build(self.irs[1],BuildConfig(projection_rules=RULES,cost_policy_version=POLICY));site=next(s for s in b.program.op_sites() if s.op.op_id=='prefix_copy');self.assertIsInstance(site.op,Compute);self.assertEqual(audit_program(self.irs[1],b).status,'pass')
    def test_positive_matrix_compute_only(self):
        from tilesight.modeling.ops.schema import GemmOpSpec
        b=build(self.irs[3],BuildConfig(projection_rules=RULES,cost_policy_version=POLICY));site=next(s for s in b.program.op_sites() if s.op.op_id=='matrix_contract');self.assertIsInstance(site.op.spec,GemmOpSpec);self.assertEqual(audit_program(self.irs[3],b).status,'pass')
    def test_four_receipts_versioned(self):
        for b in self.bundles:
            r=extract(b,FrontendConfig()).rule_receipt;self.assertEqual(r.family.status,'matched');self.assertTrue(r.intrinsics);self.assertTrue(all(x.call_sites and x.sources for x in r.intrinsics))
    def test_unpinned_architecture_rejected(self):
        b=self.bundles[0];a=next(a for a in b.artifacts if a.role=='llvm');alter=replace(a,payload=a.payload.replace('"target-cpu"="xcore1000"','"target-cpu"="unknown"'))
        with self.assertRaises(Exception):extract(replace(b,artifacts=tuple(alter if x.id==a.id else x for x in b.artifacts)),FrontendConfig())
    def test_cost_rows_are_restricted_and_sourced(self):
        import importlib.util
        path=refs.ROOT/'TileSight_c500_20261030/tools/c500_profile.py';sp=importlib.util.spec_from_file_location('repair_c500_loader',path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);arch,_=m.load_c500()
        from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
        for i in range(4):
            b=build(self.irs[i],BuildConfig(projection_rules=RULES,cost_policy_version=POLICY));o,c=configuration(b.program,arch)
            self.assertEqual(o.capacity_policy,'error');self.assertEqual(o.missing_traffic_policy,'error')
            self.assertTrue(all(e.kind!='compute' and e.latency>0 for e in c.latency_table.entries))
            if i:self.assertTrue(any(e.kind=='sync' and e.latency==arch.barrier_latency_cycles for e in c.latency_table.entries))
    def test_extra_canonical_work_is_rejected(self):
        for i in (1,2,3):
            ir=self.irs[i];n=next(n for n in ir.nodes if n.kind=='math');extra=replace(n,id='unsupported_extra_work');root=ir.stages[0].roots[0]
            nodes=tuple(replace(x,children=x.children+(extra.id,)) if x.id==root else x for x in ir.nodes)+(extra,)
            self.reject(i,replace(ir,nodes=nodes))

    def test_arg_shortened_condition_despite_early_synthetic_hits(self):
        n=next(n for n in self.irs[2].nodes if n.id=='nan_search_loop');condition=replace(n.condition,args=(n.condition.args[0],Expr('const','i64',value=2048)));self.reject(2,self.mutate(2,n.id,condition=condition))
    def test_arg_unrestricted_output_participants(self):
        n=next(n for n in self.irs[2].nodes if n.id=='output_leader');self.reject(2,self.mutate(2,n.id,condition=replace(n.condition,op='ne')))
    def test_arg_lane_support_dropped_site(self):
        n=next(n for n in self.irs[2].nodes if n.id=='lane_identity_support');self.reject(2,self.mutate(2,n.id,native_support=replace(n.native_support,instruction_ids=n.native_support.instruction_ids[:-1])))
    def test_matrix_transposition_evidence(self):
        n=next(n for n in self.irs[3].nodes if n.matrix);self.reject(3,self.mutate(3,n.id,matrix=replace(n.matrix,transpose_b=False)))
    def test_actual_scalar_compute_dtype(self):self.program_mutation('scalar_add',lambda n:replace(n,spec=replace(n.spec,compute_dtype='fp32')))
    def test_actual_scalar_result_dtype(self):self.program_mutation('scalar_add',lambda n:replace(n,spec=replace(n.spec,result=replace(n.spec.result,storage_dtype='fp32'))))
    def test_actual_scalar_operand_binding(self):
        self.program_mutation('scalar_add',lambda n:replace(n,spec=replace(n.spec,operands=(n.spec.operands[0],n.spec.operands[0]))))
    def test_actual_matrix_batch(self):self.program_mutation('matrix_contract',lambda n:replace(n,spec=replace(n.spec,batch=2)),index=3)
    def test_actual_matrix_actor(self):self.program_mutation('matrix_contract',lambda n:replace(n,actor='compute'),index=3)
    def test_four_actual_specs_positive(self):
        for i in range(4):
            b=build(self.irs[i],BuildConfig(projection_rules=RULES,cost_policy_version=POLICY));self.assertEqual(audit_program(self.irs[i],b).status,'pass')
