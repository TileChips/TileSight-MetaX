"""Frontend stage contracts; reader works, extraction/review await M1."""
from dataclasses import dataclass
from .evidence import EvidenceBundle, EvidenceRef
from .reader import read_evidence
from .production_rules import CatalogReceipt
from ..execution_ir.schema import ExecutionIR, Alignment, Diagnostic
from ..unified_workflow.contracts import EvidenceAudit, StageNotImplemented

@dataclass(frozen=True)
class FrontendConfig:
    schema: str = "ts-c500.frontend/1.0"
    rule_versions: tuple[str, ...] = ()
    target: str = "maca/xcore1000"

@dataclass(frozen=True)
class FrontendResult:
    schema: str
    status: str
    execution_ir: ExecutionIR | None
    source_alignment: tuple[Alignment, ...]
    diagnostics: tuple[Diagnostic, ...]
    evidence_sha256: tuple[tuple[str, str], ...]
    rule_receipt: CatalogReceipt | None = None

def extract(bundle: EvidenceBundle, config: FrontendConfig) -> FrontendResult:
    if not isinstance(bundle, EvidenceBundle) or not isinstance(config, FrontendConfig): raise TypeError("versioned frontend contracts required")
    from .families.compiled import extract_compiled
    if config.schema not in {"ts-c500.frontend/1.0","ts-c500.frontend/2.0"} or config.target != "maca/xcore1000": raise ValueError("unsupported frontend target/version")
    if config.schema=="ts-c500.frontend/2.0":
        from .families.register_pointwise import extract as extract_register
        from .families.ordered_prefix import extract as extract_prefix
        from .families.bf16_prefix import extract as extract_bf16_prefix
        from .families.direct_public import extract as extract_direct
        from .families.held_private import extract as extract_held
        from .families.fixed_window import extract as extract_window
        from .families.depthwise import extract as extract_depthwise
        from .families.pointwise_conv import extract as extract_pointwise_conv
        from .families.w4a16 import extract as extract_w4
        from .families.grouped_nn import extract as extract_grouped
        from .families.conv1d import extract as extract_conv1d
        from .families.pool3d_max import extract as extract_pool3d_max
        from .families.pool1d_max import extract as extract_pool1d_max
        from .families.avg_pool1d import extract as extract_avg_pool1d
        from .families.avg_pool3d import extract as extract_avg_pool3d
        from .families.padded_average2d import extract as extract_padded_average2d
        from .families.max_pool2d import extract as extract_max_pool2d
        from .families.adaptive_max_pool2d import extract as extract_adaptive_max_pool2d
        from .families.cooperative_product import extract as extract_product
        from .families.cooperative_arg import extract as extract_arg
        from .families.cooperative_additive import extract as extract_additive
        from .families.cooperative_extreme import extract as extract_extreme
        from .families.cooperative_boolean import extract as extract_boolean
        from .families.cooperative_norm_reduction import extract as extract_norm_reduction
        from .families.adaptive_average import extract as extract_adaptive_average
        from .families.cooperative_count_nonzero import extract as extract_count_nonzero
        from .families.cooperative_normalization import extract as extract_normalization
        from .families.cooperative_rms import extract as extract_rms
        from .families.shifted_norm import extract as extract_shifted_norm
        from .families.two_pass_layer_norm import extract as extract_layer_norm
        from .families.padded_group_norm import extract as extract_padded_group_norm
        from .families.adaptive_layer_norm import extract as extract_adaptive_layer_norm
        from .families.cooperative_variance import extract as extract_variance
        from .families.cooperative_moments import extract as extract_moments
        from .families.batch_norm_infer import extract as extract_batch_norm_infer
        from .families.batch_norm_train import extract as extract_batch_norm_train
        from .families.batch_norm_backward import extract as extract_batch_norm_backward
        from .families.fused_add_norm import extract as extract_fused_add_norm
        from .parsers.static import UnsupportedSyntax
        # Stable structural priority preserves every accepted existing route.
        # A domain rejection is diagnostic; unexpected code errors propagate.
        from .families.nchw64 import extract as extract_nchw64
        from .families.conditional_pow import extract as extract_conditional_pow
        from .families.multilaunch_conv import extract as extract_multilaunch_conv
        plugins=(('multilaunch-im2col-pipeline',extract_multilaunch_conv),('conditional-pow-public-helpers',extract_conditional_pow),('nchw64-gather-matrix',extract_nchw64),('conv1d-im2col-bias',extract_conv1d),('grouped-nn-pipeline',extract_grouped),('w4-decode-matrix',extract_w4),('pointwise-conv-bias',extract_pointwise_conv),('depthwise-3x3',extract_depthwise),('register',extract_register),('ordered-prefix',extract_prefix),('bf16-prefix',extract_bf16_prefix),('direct',extract_direct),('held-private',extract_held),('window',extract_window),('adaptive-max-pool2d-indices',extract_adaptive_max_pool2d),('max-pool-3d',extract_pool3d_max),('max-pool-2d-two-stage',extract_max_pool2d),('max-pool-1d-rowreduce',extract_pool1d_max),('avg-pool-1d-shared-stage',extract_avg_pool1d),('avg-pool-3d',extract_avg_pool3d),('padded-average-2d',extract_padded_average2d),('cooperative-product',extract_product),('fused-add-normalization',extract_fused_add_norm),('adaptive-layer-norm',extract_adaptive_layer_norm),('bounded M1',lambda value:extract_compiled(value,with_receipt=True)),('cooperative-arg',extract_arg),('cooperative-additive',extract_additive),('cooperative-extreme',extract_extreme),('cooperative-boolean',extract_boolean),('cooperative-normalization',extract_normalization),('cooperative-norm-reduction',extract_norm_reduction),('scalar-adaptive-average',extract_adaptive_average),('cooperative-count-nonzero',extract_count_nonzero),('cooperative-rms',extract_rms),('shifted-norm',extract_shifted_norm),('two-pass-layer-norm',extract_layer_norm),('cooperative-two-pass-moments',extract_moments),('cooperative-variance-std',extract_variance),('batch-norm-training-backward',extract_batch_norm_backward),('batch-norm-training-forward',extract_batch_norm_train),('batch-norm-inference',extract_batch_norm_infer),('padded-group-norm',extract_padded_group_norm))
        gaps=[]
        for label,plugin in plugins:
            try:ir,receipt=plugin(bundle);break
            except UnsupportedSyntax as gap:gaps.append(label+'='+str(gap))
        else:raise UnsupportedSyntax('M2 domains: '+'; '.join(gaps))
    else:ir,receipt = extract_compiled(bundle,with_receipt=True)
    from .metadata_contract import canonical_metadata
    ir=canonical_metadata(ir)
    if config.rule_versions and tuple(config.rule_versions) != ir.rule_versions: raise ValueError("requested frontend rule version does not match structural evidence")
    return FrontendResult(config.schema,"extracted",ir,ir.alignments,ir.diagnostics,tuple((a.id,a.receipt.sha256) for a in bundle.artifacts),receipt)

def audit_evidence(bundle: EvidenceBundle, execution_ir: ExecutionIR, alignment: tuple[Alignment, ...]) -> EvidenceAudit:
    if not isinstance(bundle,EvidenceBundle) or not isinstance(execution_ir,ExecutionIR): raise StageNotImplemented("audit_evidence")
    if execution_ir.frontend_version == "compiled-multilaunch-im2col-pipeline/1":
        from .pipeline_audit import audit
    elif execution_ir.frontend_version == "compiled-conditional-pow-public-helpers/1":
        from .pow_audit import audit
    elif execution_ir.frontend_version == "compiled-nchw64-gather-matrix/1":
        from .nchw64_audit import audit
    elif execution_ir.frontend_version == "compiled-conv1d-im2col-bias/1":
        from .conv1d_audit import audit
    elif execution_ir.frontend_version == "compiled-grouped-nn-pipeline/1":
        from .grouped_audit import audit
    elif execution_ir.frontend_version == "compiled-w4a16-decode-matrix/1":
        from .w4_audit import audit
    elif execution_ir.frontend_version == "compiled-pointwise-conv-bias/1":
        from .pointwise_audit import audit
    elif execution_ir.frontend_version == "compiled-depthwise-3x3/1":
        from .depthwise_audit import audit
    elif execution_ir.frontend_version == "compiled-structural-frontend/2" and "m1.matrix_batched_nn/2" in execution_ir.rule_versions:
        from .bmm_audit import audit
    elif execution_ir.frontend_version == "compiled-adaptive-max-pool2d-indices/1":
        from .adaptive_max_pool2d_audit import audit
    elif execution_ir.frontend_version in {"compiled-fused-add-rms-norm/1", "compiled-fused-add-layer-norm/1"}:
        from .fused_add_norm_audit import audit
    elif execution_ir.frontend_version == "compiled-adaptive-layer-norm/1":
        from .adaptive_layer_norm_audit import audit
    elif execution_ir.frontend_version == "compiled-two-pass-layer-norm/1":
        from .layer_norm_audit import audit
    elif execution_ir.frontend_version == "compiled-padded-group-norm/1":
        from .padded_group_norm_audit import audit
    elif execution_ir.frontend_version in {"compiled-two-pass-mean-variance/1", "compiled-two-pass-mean-variance/2", "compiled-two-pass-mean-variance/3"}:
        from .moments_audit import audit
    elif execution_ir.frontend_version in {"compiled-cooperative-variance-std/1", "compiled-cooperative-variance-std/2", "compiled-cooperative-variance-std/3"}:
        from .variance_audit import audit
    elif execution_ir.frontend_version == "compiled-batch-norm-training-forward/1":
        from .batch_norm_train_audit import audit
    elif execution_ir.frontend_version == "compiled-batch-norm-training-backward/1":
        from .batch_norm_backward_audit import audit
    elif execution_ir.frontend_version == "compiled-batch-norm-inference/1":
        from .batch_norm_audit import audit
    elif execution_ir.frontend_version == "compiled-cooperative-normalization/1":
        from .normalization_audit import audit
    elif execution_ir.frontend_version == "compiled-shifted-two-moment-affine/1":
        from .shifted_norm_audit import audit
    elif execution_ir.frontend_version == "compiled-cooperative-rms/1":
        from .rms_audit import audit
    elif execution_ir.frontend_version == "compiled-cooperative-count-nonzero/1":
        from .count_nonzero_audit import audit
    elif execution_ir.frontend_version == "compiled-scalar-adaptive-average/1":
        from .adaptive_average_audit import audit
    elif execution_ir.frontend_version == "compiled-cooperative-norm-reduction/1":
        from .norm_reduction_audit import audit
    elif execution_ir.frontend_version == "compiled-cooperative-boolean/1":
        from .boolean_audit import audit
    elif execution_ir.frontend_version == "compiled-cooperative-extreme/1":
        from .extreme_audit import audit
    elif execution_ir.frontend_version == "compiled-cooperative-additive/1":
        from .additive_audit import audit
    elif execution_ir.frontend_version == "compiled-cooperative-arg/1":
        from .arg_audit import audit
    elif execution_ir.frontend_version == "compiled-cooperative-product/1":
        from .product_audit import audit
    elif execution_ir.frontend_version == "compiled-fixed-window-frontend/1":
        from .window_audit import audit
    elif execution_ir.frontend_version == "compiled-padded-average2d/1":
        from .padded_average2d_audit import audit
    elif execution_ir.frontend_version == "compiled-max-pool3d-scalar-tile/1":
        from .pool3d_max_audit import audit
    elif execution_ir.frontend_version == "compiled-max-pool1d-rowreduce/1":
        from .pool1d_max_audit import audit
    elif execution_ir.frontend_version == "compiled-avg-pool3d-two-path/1":
        from .avg_pool3d_audit import audit
    elif execution_ir.frontend_version == "compiled-avg-pool1d-shared-stage/1":
        from .avg_pool1d_audit import audit
    elif execution_ir.frontend_version == "compiled-max-pool2d-two-stage/1":
        from .max_pool2d_audit import audit
    elif execution_ir.frontend_version == "compiled-held-private-map-frontend/1":
        from .held_audit import audit
    elif execution_ir.frontend_version == "compiled-direct-public-map-frontend/1":
        from .direct_audit import audit
    elif execution_ir.frontend_version == "compiled-bf16-prefix-frontend/1":
        from .bf16_prefix_audit import audit
    elif execution_ir.frontend_version == "compiled-ordered-prefix-frontend/1":
        from .ordered_prefix_audit import audit
    elif execution_ir.frontend_version in {"compiled-register-value-frontend/1","compiled-register-value-frontend/2","compiled-register-value-frontend/3"}:
        from .register_audit import audit
    else:
        from .independent_audit import audit
    from .metadata_contract import audit_resources
    resources_audit=audit_resources(bundle,execution_ir)
    if resources_audit.status!='pass':return resources_audit
    from .shared_layout import LEGACY_VERSIONS,audit_layout
    if execution_ir.frontend_version in LEGACY_VERSIONS:
        layout_audit=audit_layout(bundle,execution_ir)
        if layout_audit.status!='pass':return layout_audit
    result=audit(bundle, execution_ir, alignment)
    if execution_ir.frontend_version in LEGACY_VERSIONS:
        from dataclasses import replace
        result=replace(result,lines=layout_audit.lines+result.lines,diagnostics=layout_audit.diagnostics+result.diagnostics)
    from dataclasses import replace
    result=replace(result,lines=resources_audit.lines+result.lines,diagnostics=resources_audit.diagnostics+result.diagnostics)
    from ..unified_workflow.contracts import validate_audit
    return validate_audit(result)
