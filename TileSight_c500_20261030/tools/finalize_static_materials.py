"""Add review documentation; preserve collected facts/scientific JSON byte-for-byte."""
import sys,json,shutil
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.workflow import read,dump,sha,verify_case
OUT=ROOT.parent/'run/150Test_TS_predict_20261030';RID=(OUT/'ACTIVE_STAGE1_RUN.txt').read_text().strip();RUN=OUT/'runs'/RID
idx=read(RUN/'extracted_index.json');groups=defaultdict(list);unknown=Counter();diags=Counter();before={}
for r in idx['cases']:
 b=OUT/r['archive']
 verify_case(b,RID)
 if r['admission']=='excluded':
  (b/'report.md').write_text('# 排除项\n\n'+r['case']+'：'+r['exclusion_reason']+'。仅排除说明，没有Program、预测或APE。\n')
  continue
 old=read(b/'artifact_manifest.json');before[r['case']]=old
 facts=read(b/'static_facts.json')['facts'];ds=read(b/'diagnostics.json')
 unknown.update(f['name'] for f in facts if f['kind']=='unknown');diags.update(d['kind'] for d in ds)
 f=r['implementation'];key={k:v for k,v in f.items() if k not in {'implementation_key','generated_source_hashes','tir_hashes','llvmcmd_hashes','review_status'}}
 # Exact variant key is retained; aggregate only equal resolved implementation/config/precision/target paths.
 groupkey=json.dumps(key,sort_keys=True);groups[groupkey].append(r['case'])
 consumer={
 'scope':'Extraction facts and TS consumption reviewed separately; no Program constructed',
 'actual config/resources':'Launch can store threads; aggregate oracle does not derive occupancy from resource records. No costs chosen.',
 'source/TIR/IR math/casts':'KernelBuilder can express declared scalar work/reduction/GEMM; path-sensitive counts and intrinsic capacity require review.',
 'index/loads/stores':'Projection constraint; exact footprint/cache identity needs per-variant proof.',
 'loops/pipeline/layout':'Loop/Pipeline exist; lowered overlap/thread layout cost not automatically consumed.',
 'sync/shared':'Structural nodes possible; communication/barrier cost gap remains.',
 'classification':'static_candidate_only', 'formal_program_support':False}
 dump(b/'TS_consumption_review.json',consumer)
 summary=r['summary']
 txt='# '+r['case']+' 静态证据\n\n测量状态：'+r['measurement_status']+'（'+r['measurement_scope']+'）。\n\n'
 txt+='所选只读源：`'+r['selected_evidence']+'`。Program审核：not_started；不是预测包。\n\n'
 txt+='[事实及来源](static_facts.json) · [解析诊断](diagnostics.json) · [编译IR关联](binary_index.json) · [缓存关联](cache_associations.json) · [迁移映射](artifact_locations.json) · [TS消费边界](TS_consumption_review.json) · [hash清单](artifact_manifest.json)\n\n'
 txt+='事实数 '+str(summary['facts'])+'；通用未知事实 '+str(summary['unknown_facts'])+'；解析未知 '+str(summary['diagnostic_unknowns'])+'；冲突 '+str(len(summary['conflicts']))+'；提取阻塞 '+str(len(summary['blockers']))+'。规划差异只作对照，不覆盖实值。\n\n'
 if r['case']=='095_group_norm_fwd_s2_d2':txt+='固定选择局部编译修复PASS；原case根历史失败保留。生成源与修复后的编译输入分别原样保存，不将该差异重标为未修改官方源码。\n\n'
 if r['case']=='133_pointwise_conv2d_s2_d2':txt+='environment旧worker hash与原snapshot不同；两者保留。快照新增无bias绑定分支，本case输入存在bias，见special133事实。尚未将快照差异视为hash一致。\n\n'
 txt+='原科学JSON未重写；未读inputs.pt数据、samples时长或result时延。LLVM IR仅为编译中间证据；最终ISA融合/事务/调度、真实驻留数、历史依赖hash、完整数学路径仍未知。\n'
 (b/'report.md').write_text(txt)
 dump(b/'artifact_manifest.json',{str(p.relative_to(b)):sha(p) for p in sorted(b.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json'})
dump(RUN/'pre_documentation_manifests.json',before)
families=[]
for key,cases in groups.items():families.append({'descriptor':json.loads(key),'cases':cases,'count':len(cases),'support':'unreviewed_static_candidate','exact_variants':'implementation_classes.json'})
dump(RUN/'adapter_families.json',families)
dump(RUN/'unknown_conflict_counts.json',{'unknown_facts':dict(unknown),'unknown_fact_total':sum(unknown.values()),'diagnostics':dict(diags),'adapter_families':len(families),'all_378_require_semantic_cost_review':True})
print(json.dumps({'adapter_families':len(families),'unknown_facts':sum(unknown.values()),'diagnostics':dict(diags)}))
