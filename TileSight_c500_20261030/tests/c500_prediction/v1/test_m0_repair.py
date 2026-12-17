"""Controller R1--R4 regressions and positive contracts. Synthetic CPU data only.

No algorithm selection by case name; fixtures are manual structural witnesses.
Negative payload tests monitor actual reads, not just the final status.
"""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

from fixtures import scan_fixture, refs, c
from tilesight.c500_prediction.compiler_frontend.evidence import *
from tilesight.c500_prediction.compiler_frontend.reader import read_evidence
from tilesight.c500_prediction.execution_ir.schema import *
from tilesight.c500_prediction.execution_ir.validation import validate_ir, IRValidationError
from tilesight.c500_prediction.unified_workflow.contracts import *


def sha(raw): return hashlib.sha256(raw).hexdigest()


class CompilePairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='c500_r1_')
        self.addCleanup(self.temp.cleanup); self.root = Path(self.temp.name)
        self.source = b'actual source A'; self.binary = b'synthetic D, never loaded'
        (self.root/'compile_input.maca').write_bytes(self.source)
        (self.root/'kernel.mcbin').write_bytes(self.binary)
    def bundle(self, records, roles=('compile_input','binary'), include_records=True, source_required=True, return_ref=False):
        (self.root/'compile_invocations.json').write_text(json.dumps(records))
        names = {'compile_input':'compile_input.maca','binary':'kernel.mcbin','compile_records':'compile_invocations.json'}
        requests = [ArtifactRequest(r,r,names[r],required=source_required if r=='compile_input' else True) for r in roles]
        if include_records: requests.append(ArtifactRequest('compile_records','compile_records',names['compile_records']))
        manifest = {names[r.role]:sha((self.root/names[r.role]).read_bytes()) for r in requests}
        raw = json.dumps(manifest).encode(); (self.root/'manifest.json').write_bytes(raw)
        ref = EvidenceRef(EvidenceIdentity('contract','explicit-entry',None,'candidate'),str(self.root),(str(self.root),),
                          (ManifestRef(str(self.root/'manifest.json'),sha(raw),str(self.root)),),(),tuple(requests))
        return ref if return_ref else read_evidence(ref)
    def record(self, source=None, binary=None, folder='compile_00'):
        return {'folder':folder,'source_sha256':sha(self.source if source is None else source),
                'binary_sha256':sha(self.binary if binary is None else binary)}
    def assert_blocked(self,b):
        self.assertEqual(b.status,'blocked');self.assertIn('COMPILE_ASSOCIATION',[x.code for x in b.diagnostics])
    def test_R1_crossed_unique_matches_rejected(self):
        self.assert_blocked(self.bundle([self.record(binary=b'B'),self.record(source=b'C',folder='compile_01')]))
    def test_one_joint_record_passes_and_is_traceable(self):
        b=self.bundle([self.record()]);self.assertEqual(b.status,'ready')
        link=next(x for x in b.diagnostics if x.code=='COMPILE_INSTANCE_LINK')
        self.assertIn('compile_records#/0',link.references)
    def test_reused_source_different_binaries_unique_joint_record_passes(self):
        b=self.bundle([self.record(binary=b'other'),self.record(folder='compile_01')]);self.assertEqual(b.status,'ready')
        self.assertIn('compile_records#/1',next(d for d in b.diagnostics if d.code=='COMPILE_INSTANCE_LINK').references)
    def test_reused_binary_different_sources_unique_joint_record_passes(self):
        self.assertEqual(self.bundle([self.record(source=b'other'),self.record(folder='compile_01')]).status,'ready')
    def test_duplicate_joint_instances_rejected(self):
        self.assert_blocked(self.bundle([self.record(),self.record(folder='compile_01')]))
    def test_single_requested_artifact_still_requires_unique_record(self):
        self.assert_blocked(self.bundle([self.record(),self.record(folder='compile_01')],roles=('compile_input',)))
        self.assertEqual(self.bundle([self.record()],roles=('compile_input',)).status,'ready')
    def test_selected_source_binary_without_pair_record_blocked(self):
        self.assert_blocked(self.bundle([],include_records=False))

    def test_optional_missing_member_cannot_claim_a_requested_pair(self):
        original=Path.read_bytes
        def missing(p):
            if p.name=='compile_input.maca':raise FileNotFoundError('synthetic optional missing source')
            return original(p)
        # Pin controls before simulating an optional payload disappearing.
        ref=self.bundle([self.record()],source_required=False,return_ref=True)
        with patch.object(Path,'read_bytes',missing):
            b=read_evidence(ref)
        self.assert_blocked(b)
        self.assertTrue(any(d.severity=='warning' and d.references==('compile_input',) for d in b.diagnostics))


class ResolvedReadPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='c500_r2_');self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
    def exercise(self, mode, physical, role='tir', logical_name='tir.py', control=False):
        target=self.root/physical;target.parent.mkdir(parents=True,exist_ok=True)
        payload=b'{"measured_core_P50_us":"SENTINEL_NEVER_READ"}' if physical!='valid/tir.py' else b'# static archive text\n'
        target.write_bytes(payload); raw_pin=sha(payload)
        loc=(); reloc=(); logical='/historical/'+logical_name
        if mode=='mapping':
            raw=json.dumps({'mapping':{logical:physical}}).encode();(self.root/'locations.json').write_bytes(raw)
            loc=(LocationRef(str(self.root/'locations.json'),sha(raw),str(self.root)),)
        elif mode=='relocation':
            # Prefix mapping may map a file directly, not only a directory.
            reloc=((logical,str(target)),)
        elif mode=='symlink':
            alias=self.root/'alias'/logical_name;alias.parent.mkdir();alias.symlink_to(target);logical='alias/'+logical_name
        else: raise AssertionError(mode)
        raw=json.dumps({physical:raw_pin}).encode();(self.root/'manifest.json').write_bytes(raw)
        if control:
            alias=self.root/'scope_manifest.json';alias.symlink_to(target)
            manifests=(ManifestRef(str(alias),raw_pin,str(self.root)),);requests=()
        else:
            manifests=(ManifestRef(str(self.root/'manifest.json'),sha(raw),str(self.root)),);requests=(ArtifactRequest('payload',role,logical),)
        ref=EvidenceRef(EvidenceIdentity('contract','explicit-entry',None,'candidate'),str(self.root),(str(self.root),),manifests,loc,requests,reloc)
        opened=[];read_bytes=Path.read_bytes
        def monitor(p): opened.append(p.resolve());return read_bytes(p)
        with patch.object(Path,'read_bytes',monitor):bundle=read_evidence(ref)
        return bundle,target,opened
    def assert_not_read(self, bundle, target, opened):
        self.assertEqual(bundle.status,'blocked');self.assertNotIn(target,opened);self.assertNotIn(str(target),bundle.reads)
        self.assertNotIn('SENTINEL_NEVER_READ',repr(bundle.execution_evidence()))
        self.assertIn('RESOLVED_READ_NOT_ALLOWED',[x.code for x in bundle.diagnostics])
    def test_R2_mapping_tir_to_result_rejected_before_bytes(self):
        self.assert_not_read(*self.exercise('mapping','result.json'))
    def test_relocation_to_forbidden_payload_rejected(self):
        self.assert_not_read(*self.exercise('relocation','prediction.json'))
    def test_symlink_to_forbidden_payload_rejected(self):
        self.assert_not_read(*self.exercise('symlink','result.json'))
    def test_all_forbidden_payload_kinds_denied_after_mapping(self):
        for physical in ('prediction.json','Program.snapshot.json','samples.json','samples/tir.py','inputs.pt','params.pkl','executable.so','program.py'):
            with self.subTest(physical=physical):self.assert_not_read(*self.exercise('mapping',physical))
    def test_allowed_role_rename_is_not_implicitly_authorized(self):
        self.assert_not_read(*self.exercise('mapping','wrong_name.py'))
    def test_valid_mapping_and_relocation_preserve_static_reads(self):
        for mode in ('mapping','relocation'):
            with self.subTest(mode=mode):
                b,target,opened=self.exercise(mode,'valid/tir.py');self.assertEqual(b.status,'ready',b.diagnostics)
                self.assertIn(target,opened);self.assertEqual(b.artifact('payload').payload,'# static archive text\n')
    def test_valid_symlink_to_same_role_is_allowed(self):
        b,target,opened=self.exercise('symlink','valid/tir.py');self.assertEqual(b.status,'ready');self.assertIn(target,opened)
    def test_control_symlink_cannot_open_result(self):
        self.assert_not_read(*self.exercise('mapping','result.json',control=True))


class CollectiveBarrierTests(unittest.TestCase):
    def change_barrier(self,ir,**kw):
        return replace(ir,nodes=tuple(replace(n,**kw) if n.id=='barrier_before' else n for n in ir.nodes))
    def test_R3_participating_threads_not_collective_rounds(self):
        ir=scan_fixture();node=next(n for n in ir.nodes if n.id=='barrier_before')
        with self.assertRaisesRegex(IRValidationError,'collective barrier rounds multiply'):
            validate_ir(self.change_barrier(ir,work=replace(node.work,domains=('tiles','threads'))))
    def test_participants_cannot_be_hidden_as_preincorporated_domain(self):
        ir=scan_fixture();node=next(n for n in ir.nodes if n.id=='barrier_before')
        with self.assertRaisesRegex(IRValidationError,'collective barrier rounds multiply'):
            validate_ir(self.change_barrier(ir,work=replace(node.work,incorporated_domains=('threads',))))
    def test_alias_domain_same_participant_dimension_rejected(self):
        ir=scan_fixture();domain=replace(ir.domains[1],id='participant_alias',kind='parallel_group');ir=replace(ir,domains=ir.domains+(domain,))
        node=next(n for n in ir.nodes if n.id=='barrier_before')
        with self.assertRaisesRegex(IRValidationError,'collective barrier rounds multiply'):
            validate_ir(self.change_barrier(ir,work=replace(node.work,domains=('tiles','participant_alias'))))
    def test_cta_thread_dimension_cannot_be_relabelled_independent_group(self):
        ir=scan_fixture();domain=Domain('other_thread_axis','thread_scope','parallel_group','ty',c(2),None,'threadIdx.y','CTA thread axis',refs())
        ir=replace(ir,domains=ir.domains+(domain,),symbols=ir.symbols+(Symbol('ty','i64','thread_scope','thread'),))
        node=next(n for n in ir.nodes if n.id=='barrier_before')
        with self.assertRaisesRegex(IRValidationError,'collective barrier rounds multiply'):
            validate_ir(self.change_barrier(ir,work=replace(node.work,domains=('tiles','other_thread_axis'))))
    def test_serial_tile_count_and_participation_remain_distinct(self):
        ir=scan_fixture();self.assertEqual(validate_ir(ir)['status'],'pass')
        for node in ir.nodes:
            if node.sync:self.assertEqual(node.work.domains,('tiles',));self.assertEqual(node.sync.participants,('threads',))
    def test_empty_or_serial_participation_and_invalid_scope_rejected(self):
        ir=scan_fixture();node=next(n for n in ir.nodes if n.id=='barrier_before')
        for spec in (replace(node.sync,participants=()),replace(node.sync,participants=('tiles',)),replace(node.sync,scope='thread')):
            with self.subTest(spec=spec),self.assertRaises(IRValidationError):validate_ir(self.change_barrier(ir,sync=spec))
    def test_independent_sync_groups_are_not_blanket_banned(self):
        # Four independent groups of 32 participants. This is another manual
        # contract witness, not an automatically adapted scan or device claim.
        ir=scan_fixture();threads=replace(ir.domains[1],extent=c(32))
        group=Domain('sync_groups','thread_scope','parallel_group','group_index',c(4),None,'independent_group','independent groups of 32 threads',refs())
        ir=replace(ir,domains=(ir.domains[0],threads,ir.domains[2],group),symbols=ir.symbols+(Symbol('group_index','i64','thread_scope','loop'),))
        node=next(n for n in ir.nodes if n.id=='barrier_before')
        ir=self.change_barrier(ir,work=replace(node.work,domains=('tiles','sync_groups')),sync=replace(node.sync,scope='group'))
        self.assertEqual(validate_ir(ir)['status'],'pass')


class AuditDiagnosticTests(unittest.TestCase):
    def audit(self, status='pass', diagnostics=(), line_status='mapped'):
        line=AuditLine('fact',refs(),'kernel','tile','sync',('barrier_before',),None,'independent expectation',line_status,'' if line_status=='mapped' else 'unresolved')
        return EvidenceAudit(AUDIT_VERSION,status,'repair-test/1','independent synthetic expectation',(line,),diagnostics,'not_run')
    def test_R4_pass_with_error_rejected(self):
        with self.assertRaisesRegex(ValueError,'pass conflicts'):
            validate_audit(self.audit(diagnostics=(Diagnostic('UNRESOLVED_SYNC','error','unresolved'),)))
    def test_pass_with_active_conflict_rejected(self):
        with self.assertRaisesRegex(ValueError,'pass conflicts'):
            validate_audit(self.audit(diagnostics=(Diagnostic('SOURCE_DISAGREEMENT','conflict','unresolved'),)))
    def test_pass_with_warning_and_info_allowed_when_coverage_complete(self):
        audit=self.audit(diagnostics=(Diagnostic('COST_APPROX','warning','nonblocking declared limitation'),Diagnostic('IDENTITY_LINK','info','bound')))
        self.assertIs(validate_audit(audit),audit)
    def test_warning_cannot_override_unresolved_coverage(self):
        with self.assertRaisesRegex(ValueError,'unresolved fact coverage'):
            validate_audit(self.audit(diagnostics=(Diagnostic('NOTICE','warning','notice'),),line_status='conflict'))
    def test_partial_blocked_failed_allow_error_and_conflict_diagnostics(self):
        for status in ('partial','blocked','failed'):
            with self.subTest(status=status):
                audit=self.audit(status,(Diagnostic('GAP','error','unresolved'),Diagnostic('SOURCE','conflict','unresolved')),'unknown')
                self.assertIs(validate_audit(audit),audit)
    def test_unrecognized_diagnostic_severity_cannot_silently_pass(self):
        with self.assertRaisesRegex(ValueError,'diagnostic severity'):
            validate_audit(self.audit(diagnostics=(Diagnostic('GAP','typo','unresolved'),)))

    def test_warning_cannot_downgrade_active_conflict_or_unresolved_code(self):
        for code in ('HASH_CONFLICT','UNRESOLVED_SYNC'):
            with self.subTest(code=code),self.assertRaisesRegex(ValueError,'pass conflicts'):
                validate_audit(self.audit(diagnostics=(Diagnostic(code,'warning','still unresolved'),)))
