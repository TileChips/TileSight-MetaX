"""Recompute the two-batch budgets from MCPTI and export the TS input tables."""
from collections import Counter
import csv
from math import prod
from pathlib import Path
import re
import statistics as st

from run_peaks import (RUN, INDEX, bench, csv_file, duration_records, load)


def verified_capture(row):
    folder = RUN / row['capture']
    targets, metadata = duration_records(folder, row, row['warmup'], row['sample_count'], row['repeats'])
    durations = [r['end_ns']-r['start_ns'] for r in targets]
    with (folder/'samples.csv').open(newline='') as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows)==len(durations)
    for n,r,t in zip(durations,csv_rows,targets):
        assert [int(r[k]) for k in ('start_ns','end_ns','correlation_id','duration_ns')]==[
            t['start_ns'],t['end_ns'],t['correlation_id'],n]
    assert metadata['logical_read_bytes']==row['logical_read_bytes']==row['bytes']*row['repeats']
    assert st.median(durations)==row['p50_ns'] and row['GBps']==row['logical_read_bytes']/st.median(durations)
    assert bench.quantile(durations,.1)==row['p10_ns'] and bench.quantile(durations,.9)==row['p90_ns']
    cmd = load(folder/'command.json')
    assert cmd['returncode']==0 and not cmd['timeout']
    return durations


def verify_placement(peak):
    point, witness = peak['point'], peak['placement']
    folder = RUN / witness['capture']
    _, meta = duration_records(folder,point,0,1,witness['diagnostic_repeats'],diagnostic=True)
    assert [meta[k] for k in ('placement_entered_CTAs','placement_exited_CTAs','placement_peak_CTAs','placement_live_at_end')]==[
        point['ctas'],point['ctas'],point['ctas'],0]
    assert meta['local_bytes']==0
    stages = {name:int(ns) for name,ns in re.findall(r'stage=(\S+) monotonic_ns=(\d+)',(folder/'stderr.log').read_text())}
    rows = [r for r in load(folder/'command.json')['telemetry'] if
            stages['diagnostic_target:enqueued']+1_500_000_000<=r['start_monotonic_ns'] and
            r['end_monotonic_ns']<=stages['diagnostic_target:complete']-400_000_000]
    assert len(rows)>=3 and rows[-1]['end_monotonic_ns']-rows[0]['start_monotonic_ns']>=700_000_000
    for r in rows:
        ids = bench.ap_parse(r['AP']['stdout'])
        assert ids['entry_count']==104 and ids['active_AP_count']==witness['actual_active_AP']==point['ctas']
        assert sorted(k for k,v in ids['entries'].items() if v>0)==sorted(witness['active_AP_ids'])


def verify_recovery(path, baseline):
    d = load(path)
    assert d['recovered'] and d['initial_idle']==baseline and len(d['observations'])>=3
    for row in d['observations'][-3:]:
        assert row['qualifies'] and row['idle_process'] and row['gpu_percent']==0
        assert 'Idle' in row['throttle_active'] and set(row['throttle_active']) <= {'Idle','Low Usage'}
        assert row['mc_MHz']==baseline['mc_MHz'] and row['xcore_MHz']<=baseline['xcore_MHz']+50
        assert row['vram_used_KB']<=baseline['vram_used_KB']+65536
        assert row['hotspot_C']<=baseline['hotspot_C']+max(0,row['inlet_C']-baseline['inlet_C'])+3
    return d['elapsed_s'], d['observations'][-1]


def util(bandwidth, denom):
    return bandwidth/denom if bandwidth is not None else None


def verify_case_launch(case):
    path = Path(case['source']) / 'measurement_current/measurement.json'
    row = load(path)
    fields = [value[key] for value in row.values() if isinstance(value,dict)
              for key in ('K','launch') if isinstance(value.get(key),str)]
    observed = [(tuple(int(x) for x in grid.split(',')), tuple(int(x) for x in block.split(',')))
                for grid,block in re.findall(r'grid\s*[:=]\s*\[([0-9 ,]+)\]\s*block\s*[:=]\s*\[([0-9 ,]+)\]',
                                            '\n'.join(fields).replace('\\n','\n'),re.I)]
    grid = tuple(case['launch_grid'])
    matching = [(g,b) for g,b in observed if g==grid and prod(b)==case['threads_per_CTA']]
    assert matching, (case['case'],observed)
    return dict(measurement_archive=str(path),measurement_archive_sha256=bench.sha(path),
                measurement_block=list(matching[0][1]),measured_launch_aligned=True)


def main():
    bench.verify_freeze()
    protocol = load(RUN/'PROTOCOL.json')
    baseline = load(RUN/'IDLE_REFERENCE.json')
    cases = load(RUN/'CASE_MAP_INPUT82.json')
    final_idle_wait, final_idle = verify_recovery(RUN/'verification/final_idle.json',baseline)
    arch = {(c['arch_DDR_GBps'],c['arch_L2_GBps']) for c in cases}
    common_arch = next(iter(arch)) if len(arch)==1 else None
    auditors = Counter()
    lookup, scans = [], []
    for group in protocol['group_order']:
        want = protocol['groups'][group]
        res = load(RUN/'groups'/group/'RESULT.json')
        assert res['skipped']==want['skipped'] and res['group']==group and res['case_count']==want['case_count']
        at = RUN / res['attempt']
        before_wait, before = verify_recovery(at/'idle_before.json',baseline)
        after_wait, after = verify_recovery(at/'idle_after.json',baseline)
        assert len(res['scan'])==len(want['points'])
        for row,point in zip(res['scan'],want['points']):
            assert all(row[k]==v for k,v in point.items())
            assert row['warmup']==protocol['scan_warmups'] and row['sample_count']==protocol['scan_samples']
            auditors['accepted_scan_samples']+=len(verified_capture(row))
            auditors['scan_points']+=1
            scans.append(dict(group=group, **{k:v for k,v in row.items() if k!='placement'},
                              actual_active_AP=row.get('placement',{}).get('actual_active_AP')))
        ap, threads = want['ctas'], want['threads']
        entry = dict(group=group, active_AP=ap, threads_per_CTA=threads, launch_CTAs=ap, case_count=want['case_count'],
                     DDR_GBps=None, L2_hot_GBps=None)
        for kind,prefix in (('ddr','DDR'),('hot','L2_hot')):
            selected = res['peaks'].get(kind)
            if selected is None:
                continue
            point = selected['point']
            eligible = [r for r in res['scan'] if r['kind']==kind and r['local_bytes']==0]
            ranked = sorted(eligible,key=lambda r:-r['GBps'])
            for row in ranked:
                assert 'placement' in row
                if row['placement']['actual_active_AP']==ap:
                    assert row['id']==point['id'] and row['GBps']==selected['scan_GBps']
                    break
            else:
                raise AssertionError((group,kind,point))
            verify_placement(selected)
            auditors['placement_passes']+=1
            pooled = []
            for confirmation in selected['confirmations']:
                assert all(confirmation[k]==v for k,v in point.items())
                assert confirmation['warmup']==protocol['confirmation_warmups']
                assert confirmation['sample_count']==protocol['confirmation_samples']
                assert confirmation['local_bytes']==0
                pooled.extend(verified_capture(confirmation))
                auditors['confirmation_batches']+=1
            assert len(selected['confirmations'])==protocol['confirmation_batches']
            assert len(pooled)==selected['sample_count']==200
            auditors['accepted_confirmation_samples']+=len(pooled)
            gbps = selected['logical_read_bytes']/st.median(pooled)
            assert gbps==selected['total_GBps'] and st.median(pooled)==selected['pooled_p50_ns']
            assert selected['GBps_per_CTA']==gbps/ap
            entry.update({f'{prefix}_GBps':gbps, f'{prefix}_GBps_per_CTA':gbps/ap,
                          f'{prefix}_workset_bytes':point['bytes'], f'{prefix}_unroll':point['unroll'],
                          f'{prefix}_scan_GBps':selected['scan_GBps'], f'{prefix}_pooled_P50_us':st.median(pooled)/1000,
                          f'{prefix}_P10_us':bench.quantile(pooled,.1)/1000, f'{prefix}_P90_us':bench.quantile(pooled,.9)/1000,
                          f'{prefix}_confirm1_GBps':selected['confirmations'][0]['GBps'],
                          f'{prefix}_confirm2_GBps':selected['confirmations'][1]['GBps'],f'{prefix}_samples':len(pooled)})
        if common_arch:
            entry.update(util_DDR=util(entry['DDR_GBps'],common_arch[0]),util_L2=util(entry['L2_hot_GBps'],common_arch[1]))
        entry.update(status='certified' if len(res['peaks'])==2 else 'incomplete',
                     L1_bypass_verified=False, group_result=str(at.parent/'RESULT.json'),
                     idle_before_hotspot_C=before['hotspot_C'],idle_after_hotspot_C=after['hotspot_C'],
                     idle_before_wait_s=before_wait,idle_after_wait_s=after_wait,skipped_hot_unrolls=len(res['skipped']))
        lookup.append(entry)
    by_key = {r['group']:r for r in lookup}
    mapped = []
    for case in cases:
        row = by_key[case['group']]
        ddr,hot = row['DDR_GBps'],row['L2_hot_GBps']
        mapped.append({**case,**verify_case_launch(case),'DDR_total_GBps':ddr,'L2_hot_total_GBps':hot,
                       'Context.max_util.ddr':util(ddr,case['arch_DDR_GBps']),
                       'Context.max_util.l2':util(hot,case['arch_L2_GBps']),
                       'bandwidth_group_status':row['status']})
    auditors['groups_completed']=len(lookup)
    auditors['lookup_rows_certified']=sum(r['status']=='certified' for r in lookup)
    auditors['mapped_cases']=len(mapped)
    auditors['aligned_frozen_measured_launches']=sum(r['measured_launch_aligned'] for r in mapped)
    auditors['cases_with_both_budgets']=sum(r['bandwidth_group_status']=='certified' for r in mapped)
    auditors['skipped_hot_points']=sum(r['skipped_hot_unrolls'] for r in lookup)
    auditors['rejected_capture_attempts']=len(list((RUN/'groups').rglob('rejected.json')))
    check = load(RUN/'PROTECTION_VERIFICATION.json')
    assert check['verified'] and all(bench.sha(p)==sha for p,sha in check['files'].items())
    auditors['protected_input_files']=len(check['files'])
    csv_file(RUN/'bandwidth_lookup15.csv',lookup)
    csv_file(RUN/'case_util82.csv',mapped)
    csv_file(RUN/'scan_points.csv',scans)
    bench.write(RUN/'bandwidth_lookup15.json', dict(groups=lookup,arch_GBps=dict(DDR=common_arch[0],L2=common_arch[1]) if common_arch else None,
            formula='Context.max_util[level] = measured total GBps / archived architecture total GBps for that level',
            lookup_key=['active_AP','threads_per_CTA'],unit='GB/s = 10^9 B/s',L2_hot_is_proxy=True,L1_bypass_verified=False,
            placement_scope='same compiled function in a separate extended diagnostic',case_group_source='CASE_MAP_INPUT82.json'))
    bench.write(RUN/'case_util82.json',mapped)
    bench.write(RUN/'INDEPENDENT_VERIFICATION.json',dict(**auditors,verified=True,formal_index_sha256=bench.sha(INDEX),
        initial_idle=baseline,final_idle={k:final_idle[k] for k in baseline},final_recovery_wait_s=final_idle_wait,
        measurement_input_freeze_sha256=bench.sha(RUN/'MEASUREMENT_INPUT_FREEZE.json')))
    write_readme(lookup,auditors,common_arch,baseline,final_idle)
    files = [p for p in sorted(RUN.rglob('*')) if p.is_file() and p.name!='FILES.sha256' and
             p.relative_to(RUN).parts[0] not in {'cache','tmp'}]
    (RUN/'FILES.sha256').write_text(''.join(f'{bench.sha(p)}  {p.relative_to(RUN)}\n' for p in files))
    print(dict(auditors, delivery_files=len(files), file_list_sha256=bench.sha(RUN/'FILES.sha256')),flush=True)


def write_readme(lookup,audit,arch,baseline,final):
    lines = ['# C500 15 组独立读取吞吐峰值', '',
             f"完成 {audit['groups_completed']} 组，{audit['lookup_rows_certified']} 组获得冷读和热读两项认证预算，覆盖 {audit['cases_with_both_budgets']}/82 个 case。",
             '下表使用两批各 100 条有效 MCPTI 目标活动的合并 P50。数值均为总吞吐，单位 GB/s。', '',
             '| 活跃 AP | 线程/CTA | Case 数 | DDR 冷读 | L2 热缓存代理 | DDR util | L2 util |',
             '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    def f(v):
        return f'{v:.3f}' if v is not None else '待认证'
    for r in lookup:
        ddr,l2 = r['DDR_GBps'],r['L2_hot_GBps']
        ud,ul = r.get('util_DDR'),r.get('util_L2')
        lines.append(f"| {r['active_AP']} | {r['threads_per_CTA']} | {r['case_count']} | {f(ddr)} | {f(l2)} | "
                     f"{format(ud,'.6f') if ud is not None else '—'} | {format(ul,'.6f') if ul is not None else '—'} |")
    lines += ['', '每 CTA 使用独占地址区间，每线程执行对齐的 16 B 读取。冷读工作集约 1.625 和 3.25 GiB，向下对齐到完整 32 路 CTA tile。'
              '每条冷读样本在计时外驱逐 64 MiB，目标 kernel 只读一遍。热缓存工作集对齐到约 4 MiB，计时外预读，目标活动读 512 遍。热缓存可能包含 L1 服务。', '',
              f"扫描每点 32 次预热、25 条目标活动，共 {audit['scan_points']} 个点。由工作集容量排除的热读展开档共 {audit['skipped_hot_points']} 个。"
              '每组每种读法选扫描最快且无局部存储、通过并发诊断的配置。两批复测分别启动进程，每批 500 次预热，合并 200 条目标活动取 P50。', '',
              '长诊断使用相同的编译函数、grid、block 和地址布局，延长读取并启用 CTA 重叠计数。诊断中的 AP 遥测稳定后核对 AP 标识和重叠 CTA 数。正式样本的原子计数路径关闭。', '',
              f"恢复检查要求连续三次 GPU 空闲，显存、时钟和考虑进风温度的热点回到基线范围。初始热点 {baseline['hotspot_C']:.2f} °C，结束 {final['hotspot_C']:.2f} °C。", '',
              f"独立复算 {audit['accepted_scan_samples']:,} 条扫描和 {audit['accepted_confirmation_samples']:,} 条复测活动。"
              f"完整保留了 {audit['rejected_capture_attempts']} 批重采的原始证据。", '',
              '查表键为 `(active_AP, threads_per_CTA)`。`case_util82.csv` 以每个 case 的冻结架构总带宽计算 `Context.max_util`，TS 按活跃 AP 和驻留数分摊。', '']
    if arch:
        lines += [f'82 项采用一致的分母，DDR {arch[0]:.6f} GB/s，L2 {arch[1]:.6f} GB/s。','']
    (RUN/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
