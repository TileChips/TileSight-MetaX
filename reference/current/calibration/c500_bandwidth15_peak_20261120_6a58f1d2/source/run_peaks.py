"""Scan, verify placement and confirm C500 read budgets for the 15 launch groups."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import time

from prepare_probe import RUN, SOURCE, REFERENCE_SOURCE, REFERENCE_HELPERS, build_source


ROOT = RUN.parents[1]
spec = importlib.util.spec_from_file_location('ceiling_helpers', REFERENCE_HELPERS)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
bench.RUN = RUN
BINARY = RUN / 'build/bandwidth15_peak'
LLVM = RUN / 'build/bandwidth15_peak.ll'
GROUPS = {
    (4, 128): 4, (4, 256): 6, (8, 128): 3, (15, 128): 2, (16, 256): 4,
    (28, 128): 4, (32, 256): 10, (36, 256): 2, (49, 128): 2, (49, 256): 2,
    (56, 128): 6, (60, 128): 2, (64, 128): 13, (64, 256): 20, (98, 256): 2,
}
ORIGINAL82 = ROOT / 'run/ts_c500_ap_ratio82_20261118_f6b62b10/COMPARISON82.json'
PROFILE = ROOT / 'src/TileSight_75428c41b7a1/tilesight/arch/c500.py'
INDEX = bench.INDEX
MiB = 1 << 20
UNROLLS = (4, 8, 16, 32)
SCAN_WARMUPS, SCAN_SAMPLES = 32, 25
CONFIRM_WARMUPS, CONFIRM_SAMPLES, CONFIRM_BATCHES = 500, 100, 2
HOT_REPEATS = 512
RESOURCE_FIELDS = ('registers_per_thread', 'local_bytes', 'shared_bytes')


def load(path):
    return json.loads(Path(path).read_text())


def group_id(ap, threads):
    return f'ap{ap:02d}_t{threads}'


def csv_file(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        out = csv.DictWriter(stream, fields)
        out.writeheader()
        out.writerows(rows)


def collect_case_map():
    cases, counts = [], Counter()
    dependencies = [INDEX, ORIGINAL82, PROFILE, ROOT / 'C500_PREDICTION_DEFAULTS.json']
    for source in load(ORIGINAL82):
        name = source['case']
        current = Path(source['source_path'])
        assert current.name == 'prediction_current' and current.parent.name == name
        prog = current / 'program_snapshot.json'
        config = current / 'configuration.json'
        [launch] = load(prog)['launches']
        axes = {v['name']: v['extent'] for v in launch['work_axes']}
        grid = launch['grid'] or [axes.get(axis, 1) for axis in ('bx', 'by', 'bz')]
        count, threads = math.prod(grid), launch['threads']
        assert source['active_AP'] == count, (name, grid, source['active_AP'])
        arch = load(config)['architecture']
        assert arch['sm_count'] == 104
        counts[count, threads] += 1
        cases.append(dict(case=name, source=str(current), group=group_id(count, threads),
                          launch_grid=grid, target_active_AP=count, threads_per_CTA=threads,
                          arch_DDR_GBps=arch['ddr_bandwidth']/1e9,
                          arch_L2_GBps=arch['l2_bandwidth']/1e9,
                          program_sha256=bench.sha(prog), configuration_sha256=bench.sha(config)))
        dependencies += [prog, config]
    assert len({r['case'] for r in cases}) == len(cases) == 82 and counts == GROUPS, counts
    return cases, {str(p):bench.sha(p) for p in dependencies}


def group_points(ap, threads):
    full_tile = ap * threads * 16
    # All DDR unrolls see exactly the same complete tiles. Hot uses the largest
    # thread-group-aligned payload at or below 4 MiB, with a bounded tail tile.
    points, skipped = [], []
    for kind, sizes in (('ddr', (1664, 3328)), ('hot', (4,))):
        alignment = full_tile*max(UNROLLS) if kind == 'ddr' else full_tile
        for size in sizes:
            actual = size*MiB//alignment*alignment
            for u in UNROLLS:
                p = dict(id=f'{kind}_{size}MiB_u{u}', kind=kind, ctas=ap, threads=threads,
                         nominal_bytes=size*MiB, bytes=actual, unroll=u,
                         repeats=1 if kind == 'ddr' else HOT_REPEATS)
                if actual < full_tile*u:
                    skipped.append({**p, 'reason': 'workset has fewer independent offsets per thread than requested unroll'})
                else:
                    points.append(p)
    return points, skipped


def get_number(output, pattern):
    match = re.search(pattern, output, flags=re.M | re.I)
    if not match:
        raise ValueError(f'Telemetry field unavailable: {pattern}')
    return float(match[1])


def idle_snapshot():
    commands = {
        'process':'--show-process', 'usage':'--show-usage', 'clock':'--show-clock',
        'temperature':'--show-temperature', 'throttle':'--show-clk-tr', 'memory':'--show-memory',
    }
    raw = {k:bench.command(['mx-smi', flag], 5) for k,flag in commands.items()}
    if any(r['returncode'] != 0 for r in raw.values()):
        raise RuntimeError('mx-smi failed during GPU recovery')
    s = {k:r['stdout'] for k,r in raw.items()}
    return dict(utc=bench.now(), raw=raw, idle_process='no process found' in s['process'].lower(),
                gpu_percent=get_number(s['usage'], r'^\s*GPU\s*:\s*(\d+(?:\.\d+)?)\s*%'),
                xcore_MHz=get_number(s['clock'], r'^\s*XCORE\s*:\s*(\d+)\s+MHz'),
                mc_MHz=get_number(s['clock'], r'^\s*MC\s*:\s*(\d+)\s+MHz'),
                hotspot_C=get_number(s['temperature'], r'^\s*hotspot\(sensor1\)\s*:\s*(\d+(?:\.\d+)?)\s*C'),
                inlet_C=get_number(s['temperature'], r'^\s*air-inlet\s*:\s*(\d+(?:\.\d+)?)\s*C'),
                vram_used_KB=get_number(s['memory'], r'^\s*vram used\s*:\s*(\d+)\s+KB'),
                throttle_active=[a.strip() for a in re.findall(r'^\s*([^:\n]+):\s*Active\s*$', s['throttle'], re.M)])


def recover(path, initial=None):
    observations = []
    started = time.monotonic()
    good = []
    while time.monotonic() - started < 240:
        obs = idle_snapshot()
        ok = (obs['idle_process'] and obs['gpu_percent'] == 0 and 'Idle' in obs['throttle_active']
              and not set(obs['throttle_active']) - {'Idle', 'Low Usage'})
        if initial:
            temp_limit = initial['hotspot_C'] + max(0,obs['inlet_C']-initial['inlet_C']) + 3.0
            ok = (ok and obs['xcore_MHz'] <= initial['xcore_MHz']+50 and obs['mc_MHz'] == initial['mc_MHz']
                  and obs['hotspot_C'] <= temp_limit and obs['vram_used_KB'] <= initial['vram_used_KB']+65536)
            obs['hotspot_limit_C'] = temp_limit
        obs['qualifies'] = ok
        observations.append(obs)
        good = good + [obs] if ok else []
        bench.write(path, dict(initial_idle=initial, observations=observations, recovered=len(good)>=3,
                               elapsed_s=time.monotonic()-started))
        if len(good) >= 3:
            reference = {k:statistics.median(s[k] for s in good) for k in
                         ('xcore_MHz','mc_MHz','hotspot_C','inlet_C','vram_used_KB')}
            print(f'IDLE {path.stem}: {reference}, wait {time.monotonic()-started:.1f}s', flush=True)
            return reference
        time.sleep(2)
    raise TimeoutError(f'GPU idle recovery timed out; see {path}')


def arguments(point, folder, mode, warmups, samples, repeats):
    return [str(BINARY), mode, point['kind'], str(point['ctas']), str(point['threads']),
            str(point['unroll']), str(point['bytes']), str(repeats), str(warmups), str(samples),
            str(folder/'mcpti_activity.json'), str(folder/'runtime_metadata.json')]


def duration_records(folder, point, warmups, samples, repeats, diagnostic=False):
    raw = load(folder/'mcpti_activity.json')
    metadata = load(folder/'runtime_metadata.json')
    assert raw['error'] == '' and raw['dropped_records'] == 0
    records = sorted(raw['records'], key=lambda a:a['correlation_id'])
    assert len({r['correlation_id'] for r in records}) == len(records)
    assert len({(r['device_id'],r['context_id'],r['stream_id']) for r in records}) == 1
    assert all(a['end_ns'] <= b['start_ns'] for a,b in zip(records,records[1:])), 'MCPTI activities overlap on the same stream'
    if diagnostic:
        assert len(records)==1
        targets = records
    else:
        assert len(records)==samples*2
        targets = records[1::2]
        preamble = 'evict_region' if point['kind']=='ddr' else 'prewarm_read'
        assert all(preamble in r['name'] for r in records[::2])
    symbol = f"ILi{point['threads']}ELi{point['unroll']}EE"
    assert len(targets)==samples and all('ceiling_read' in r['name'] and symbol in r['name'] for r in targets)
    for r in targets:
        assert (r['grid_x'],r['grid_y'],r['grid_z']) == (point['ctas'],1,1)
        assert (r['block_x'],r['block_y'],r['block_z']) == (point['threads'],1,1)
        assert r['end_ns']>r['start_ns'] and r['device_id']==0
    assert metadata['uuid']==bench.UUID and metadata['kind']==point['kind'] and metadata['numerical_valid']
    assert metadata['mode']==('diagnostic' if diagnostic else 'formal')
    assert metadata['launch_ctas']==point['ctas'] and metadata['threads_per_cta']==point['threads']
    assert metadata['working_set_bytes']==point['bytes'] and metadata['source_unroll']==point['unroll']
    assert metadata['warmup']==warmups and metadata['samples']==samples and metadata['repeats']==repeats
    assert metadata['logical_read_bytes']==repeats*point['bytes']
    assert metadata['full_output_vectors_checked']==point['ctas']*point['threads']
    assert all(r['registers_per_thread']==metadata['registers_per_thread'] and
               r['static_shared_memory_bytes']==metadata['shared_bytes'] for r in targets)
    return targets, metadata


def formal_sample(point, folder, warmups, samples, timeout):
    for attempt in range(1,4):
        f = folder/f'capture{attempt}'
        f.mkdir(parents=True)
        bench.checked(arguments(point, f, 'formal', warmups, samples, point['repeats']),
                      f/'command.json', timeout, native=True)
        try:
            targets, metadata = duration_records(f, point, warmups, samples, point['repeats'])
        except AssertionError as error:
            bench.write(f/'rejected.json', dict(reason=str(error), scope='invalid trace or validation; whole capture excluded'))
            print(f'REJECT {f.relative_to(RUN)}: {error}', flush=True)
            if attempt == 3:
                raise
            continue
        ns = [r['end_ns']-r['start_ns'] for r in targets]
        csv_file(f/'samples.csv', [dict(correlation_id=r['correlation_id'],start_ns=r['start_ns'],end_ns=r['end_ns'],
                                       duration_ns=n) for r,n in zip(targets,ns)])
        result = {**point, **{k:metadata[k] for k in RESOURCE_FIELDS}, 'capture':str(f.relative_to(RUN)),
                  'warmup':warmups, 'sample_count':samples, 'p10_ns':bench.quantile(ns,.1),
                  'p50_ns':statistics.median(ns), 'p90_ns':bench.quantile(ns,.9),
                  'logical_read_bytes':metadata['logical_read_bytes'],
                  'GBps':metadata['logical_read_bytes']/statistics.median(ns)}
        bench.write(f/'result.json', result)
        return result, ns
    raise AssertionError('No accepted MCPTI capture')


def diagnose(point, folder, scan):
    ap = point['ctas']
    # Use the observed per-pass time to make the diagnostic long enough for
    # the AP counters to age out initialization without an excessive kernel.
    for attempt, seconds in enumerate((5.5, 9.0),1):
        f = folder/f'attempt{attempt}'
        repeats = max(1, math.ceil(seconds*1e9*point['repeats']/scan['p50_ns']))
        observation = bench.monitored(arguments(point, f, 'diagnostic', 0, 1, repeats), f, 45)
        _, metadata = duration_records(f, point, 0, 1, repeats, diagnostic=True)
        assert all(metadata[k]==scan[k] for k in RESOURCE_FIELDS)
        stages = {k:int(n) for k,n in re.findall(r'stage=(\S+) monotonic_ns=(\d+)',(f/'stderr.log').read_text())}
        start = stages['diagnostic_target:enqueued']+1_500_000_000
        end = stages['diagnostic_target:complete']-400_000_000
        window = [v for v in observation['telemetry'] if start<=v['start_monotonic_ns']<=v['end_monotonic_ns']<=end]
        active_sets = [tuple(k for k,v in x['AP_parsed']['entries'].items() if v>0) for x in window]
        counts = [x['AP_parsed']['active_AP_count'] for x in window]
        certified = (len(window)>=3 and set(counts)=={ap} and len(set(active_sets))==1 and
                     window[-1]['end_monotonic_ns']-window[0]['start_monotonic_ns']>=700_000_000 and
                     metadata['placement_entered_CTAs']==metadata['placement_exited_CTAs']==metadata['placement_peak_CTAs']==ap and
                     metadata['placement_live_at_end']==0)
        result = dict(actual_active_AP=ap if certified else None, peak_overlapping_CTAs=metadata['placement_peak_CTAs'],
                      counts=counts, active_AP_ids=list(active_sets[0]) if certified else None,
                      firsthand_windows=len(window), capture=str(f.relative_to(RUN)),
                      diagnostic_repeats=repeats, stable_AP_set=len(set(active_sets))==1)
        bench.write(f/'placement.json', result)
        if certified:
            return result
    return result


def prepare():
    examples, protected = collect_case_map()
    plans = {}
    for (ap,threads), count in GROUPS.items():
        points, skipped = group_points(ap, threads)
        plans[group_id(ap,threads)] = dict(ctas=ap, threads=threads, case_count=count, points=points, skipped=skipped)
    build_source()
    options = ['/opt/maca/mxgpu_llvm/bin/mxcc','-x','maca','--offload-arch=xcore1000','-O3','-std=c++17']
    env = {label: bench.checked(cmd,RUN/'verification'/f'{label}.command.json',15) for label,cmd in {
        'gpu':['mx-smi','-L'], 'versions':['mx-smi','--show-version'], 'compiler':[options[0],'--version'],
        'hardware':['mx-smi','--show-hwinfo'],
    }.items()}
    assert bench.UUID in env['gpu']['stdout']
    bench.checked(options+[str(SOURCE),'-ldl','-Wl,-rpath,/opt/maca/lib','-o',str(BINARY)], RUN/'build/binary.command.json',120)
    bench.checked(options+['-maca-device-only','-S','-emit-llvm',str(SOURCE),'-o',str(LLVM)],RUN/'build/llvm.command.json',120)
    functions = dict(re.findall(r'^define\b[^\n]*@([^\s(]*ceiling_read[^\s(]*)\([^\n]*\{\n(.*?)^\}', LLVM.read_text(), re.M|re.S))
    static = {}
    for threads in (128,256):
        for u in UNROLLS:
            [(name,body)] = [(name,body) for name,body in functions.items() if f'ILi{threads}ELi{u}EE' in name]
            loads = body.count('load volatile <4 x i32>')
            assert loads>=u and 'store <4 x i32>' in body
            static[f't{threads}_u{u}'] = dict(symbol=name, llvm_vector_load_sites=loads, llvm_vector_width_B=16)
    bench.write(RUN/'STATIC_AUDIT.json', static)
    device = json.loads(bench.checked([str(BINARY),'info'],RUN/'verification/device_info.command.json',15)['stdout'])
    assert (device['uuid'],device['ap_count'],device['warp_size'],device['l2_bytes'])==(bench.UUID,104,64,8*MiB)
    bench.write(RUN/'DEVICE.json', device)
    baseline = recover(RUN/'verification/initial_idle.json')
    for threads in (128,256):
        for kind in ('ddr','hot'):
            p = dict(id='smoke',kind=kind,ctas=4,threads=threads,unroll=4,bytes=4*MiB,repeats=1 if kind=='ddr' else 4)
            formal_sample(p,RUN/'verification'/f'smoke_t{threads}_{kind}',1,2,30)
    bench.write(RUN/'IDLE_REFERENCE.json', baseline)
    bench.write(RUN/'CASE_MAP_INPUT82.json', examples)
    bench.write(RUN/'PROTECTED_BEFORE.json', protected)
    bench.write(RUN/'PROTOCOL.json', dict(groups=plans, group_order=[group_id(a,t) for a,t in GROUPS],
        scan_warmups=SCAN_WARMUPS, scan_samples=SCAN_SAMPLES, confirmation_batches=CONFIRM_BATCHES,
        confirmation_warmups=CONFIRM_WARMUPS, confirmation_samples=CONFIRM_SAMPLES,
        units='GB/s = logical bytes / MCPTI integer elapsed ns', device_uuid=device['uuid'],
        read_shape='contiguous aligned 16 B per thread; exclusive CTA slice; full checksum of every output lane',
        cold='64 MiB evict before each sample; one pass; nominal DDR sizes aligned down to a full 32-way CTA tile',
        hot='largest thread-group aligned workset <= 4 MiB; then prewarm and repeat 512 passes; L1 bypass unverified',
        selection='descending scan GB/s, zero local bytes, matching AP/overlap evidence, retain first certified point for each kind',
        budget='logical bytes divided by pooled P50 of two confirmation batches, independent fresh processes',
        placement='same compiled target, exact grid/block, address shape and resources; more repeats and diagnostic-only CTA counters; three+ stable AP-ID readings',
        recovery='after process exit, three consecutive snapshots with idle process/utilization/frequency, no active thermal/power limit, VRAM within 64 MiB of baseline, hotspot within 3 C accounting for inlet drift',
        source_data='launch geometry and frozen architecture budgets; target operator latencies excluded from peak selection'))
    files = [SOURCE,BINARY,LLVM,Path(__file__),Path(__file__).with_name('prepare_probe.py'),RUN/'PROTOCOL.json',
             RUN/'CASE_MAP_INPUT82.json',RUN/'IDLE_REFERENCE.json',RUN/'STATIC_AUDIT.json',RUN/'DEVICE.json',RUN/'PROTECTED_BEFORE.json']
    dependencies = [REFERENCE_SOURCE,REFERENCE_HELPERS,bench.COLLECTOR,bench.OLD/'source/collector.cpp',
                    Path('/opt/maca/lib/libmcpti.so'),Path('/opt/maca/lib/libmcruntime.so')]
    bench.write(RUN/'MEASUREMENT_INPUT_FREEZE.json', dict(created_UTC=bench.now(),
        files={str(p.relative_to(RUN)):bench.sha(p) for p in files},
        dependencies={str(p):bench.sha(p) for p in dependencies}))
    print('SMOKE passed (both thread counts and cache modes); 15 groups frozen',flush=True)


def one_group(plan, folder):
    results, peaks = [], {}
    for p in plan['points']:
        row, _ = formal_sample(p, folder/'scan'/p['id'],SCAN_WARMUPS,SCAN_SAMPLES,180)
        results.append(row)
        bench.write(folder/'scan.partial.json',results)
        print(f"SCAN {folder.parent.name} {p['id']} {row['GBps']:.3f} GB/s, local={row['local_bytes']} B/thread",flush=True)
    for kind in ('ddr','hot'):
        ranked = sorted((r for r in results if r['kind']==kind and r['local_bytes']==0),key=lambda r:-r['GBps'])
        for scan in ranked:
            point = next(p for p in plan['points'] if p['id']==scan['id'])
            witness = diagnose(point, folder/'diagnostic'/point['id'], scan)
            scan['placement'] = witness
            if witness['actual_active_AP'] is None:
                print(f"AP UNKNOWN {folder.parent.name} {point['id']}: {witness['counts']}",flush=True)
                continue
            batches, samples = [], []
            deadline = max(90,60+math.ceil(3e-9*(CONFIRM_WARMUPS+CONFIRM_SAMPLES)*scan['p50_ns']))
            for n in range(1,CONFIRM_BATCHES+1):
                print(f"CONFIRM {folder.parent.name} {point['id']} batch {n}, {witness['actual_active_AP']} AP verified",flush=True)
                row, ns = formal_sample(point,folder/'confirmation'/f"{point['id']}_batch{n}",
                                        CONFIRM_WARMUPS,CONFIRM_SAMPLES,deadline)
                assert all(row[k]==scan[k] for k in RESOURCE_FIELDS)
                batches.append(row)
                samples.extend(ns)
            pooled_p50 = statistics.median(samples)
            gbps = scan['logical_read_bytes']/pooled_p50
            peaks[kind] = dict(point=point, placement=witness, scan_GBps=scan['GBps'], confirmations=batches,
                               pooled_p50_ns=pooled_p50, pooled_p10_ns=bench.quantile(samples,.1),
                               pooled_p90_ns=bench.quantile(samples,.9), sample_count=len(samples),
                               logical_read_bytes=scan['logical_read_bytes'], total_GBps=gbps,
                               GBps_per_CTA=gbps/point['ctas'], hot_L1_bypass_verified=False)
            bench.write(folder/'peaks.partial.json', peaks)
            break
    return dict(scan=results,peaks=peaks,skipped=plan['skipped'],case_count=plan['case_count'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    for name in ('build','tmp','cache','groups','verification'):
        (RUN/name).mkdir(exist_ok=True)
    stage='lock'
    try:
        with ExitStack() as stack:
            for path in (ROOT/'gpu.lock',ROOT/'run/gemm_maca_pilot_20261019/gpu.lock'):
                fcntl.flock(stack.enter_context(path.open('rb')),fcntl.LOCK_EX|fcntl.LOCK_NB)
            stage='prepare'
            if not args.resume:
                assert not (RUN/'MEASUREMENT_INPUT_FREEZE.json').exists()
                prepare()
            bench.verify_freeze()
            plan=load(RUN/'PROTOCOL.json')
            idle=load(RUN/'IDLE_REFERENCE.json')
            for i,key in enumerate(plan['group_order'],1):
                stage=key
                group=RUN/'groups'/key
                summary=group/'RESULT.json'
                if summary.exists():
                    assert args.resume
                    continue
                attempt=group/f'attempt{len(list(group.glob("attempt*")))+1:02d}'
                recover(attempt/'idle_before.json',idle)
                print(f'START {i}/15 {key}',flush=True)
                result=one_group(plan['groups'][key],attempt)
                recover(attempt/'idle_after.json',idle)
                bench.write(summary,{**result,'group':key,'attempt':str(attempt.relative_to(RUN))})
                print(f"DONE {i}/15 {key}: " + ', '.join(f'{k} {v["total_GBps"]:.3f} GB/s' for k,v in result['peaks'].items()),flush=True)
            stage='verify'
            bench.verify_freeze()
            before=load(RUN/'PROTECTED_BEFORE.json')
            after={p:bench.sha(p) for p in before}
            assert before==after
            bench.write(RUN/'PROTECTION_VERIFICATION.json', dict(files=after,verified=True))
            recover(RUN/'verification/final_idle.json',idle)
            print('ALL GROUPS FINISHED',flush=True)
    except BaseException as error:
        bench.write(RUN/'verification'/f'failure_{time.monotonic_ns()}.json',dict(stage=stage,error=repr(error),utc=bench.now()))
        raise


if __name__=='__main__':
    main()
