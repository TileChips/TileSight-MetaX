"""Adapt the frozen C500 64-CTA probe for both thread counts and placement checks."""
from pathlib import Path


RUN = Path(__file__).resolve().parents[1]
REFERENCE = RUN.parent / 'c500_bandwidth64_peak_20261118_cb093d86'
REFERENCE_SOURCE = REFERENCE / 'source/bandwidth64_peak.maca'
REFERENCE_HELPERS = REFERENCE / 'source/ceiling_helpers.py'
SOURCE = RUN / 'source/bandwidth15_peak.maca'


def build_source():
    source = REFERENCE_SOURCE.read_text()
    edits = [
        ('void ceiling_read(const volatile V16* input,V16* output,uint32_t per_cta,uint32_t repeats) {\n'
         '  read_body<T,U>(input,output,per_cta,repeats);\n}',
         '''void ceiling_read(const volatile V16* input, V16* output, uint32_t per_cta,
                      uint32_t repeats, unsigned* overlap) {
  if (overlap != nullptr) {
    if (threadIdx.x == 0) {
      unsigned concurrent = atomicAdd(overlap, 1U) + 1;
      atomicMax(overlap + 1, concurrent);
      atomicAdd(overlap + 2, 1U);
    }
    __syncthreads();
  }
  read_body<T,U>(input,output,per_cta,repeats);
  if (overlap != nullptr) {
    __syncthreads();
    if (threadIdx.x == 0) {
      atomicAdd(overlap + 3, 1U);
      atomicSub(overlap, 1U);
    }
  }
}'''),
        ('  stage("allocation:end");',
         '''  if (reinterpret_cast<uintptr_t>(input) % 16 != 0) return 19;
  unsigned* overlap = nullptr;
  if (a.mode == "diagnostic") {
    CHECK(mcMalloc(&overlap, 4 * sizeof(unsigned)));
    CHECK(mcMemset(overlap, 0, 4 * sizeof(unsigned)));
  }
  stage("allocation:end");'''),
        ('(input,output,per_cta,a.repeats);};', '(input,output,per_cta,a.repeats,overlap);};'),
        ('  std::ofstream out(a.metadata);',
         '''  unsigned counts[4]{};
  if (overlap != nullptr) {
    CHECK(mcMemcpy(counts, overlap, sizeof(counts), mcMemcpyDeviceToHost));
    CHECK(mcFree(overlap));
  }
  std::ofstream out(a.metadata);'''),
        ('    <<"\\\"numerical_valid\\\":"',
         '''    <<"\\\"placement_live_at_end\\\":"<<counts[0]<<",\\\"placement_peak_CTAs\\\":"<<counts[1]<<",\\n"
    <<"\\\"placement_entered_CTAs\\\":"<<counts[2]<<",\\\"placement_exited_CTAs\\\":"<<counts[3]<<",\\n"
    <<"\\\"numerical_valid\\\":"'''),
        ('  if(a.ctas!=64||a.threads!=128||(a.kind!="ddr"&&a.kind!="hot")||a.warmup<0||a.samples<1)return 17;\n'
         '  if(a.unroll==4)return run<128,4>(a);\n'
         '  if(a.unroll==8)return run<128,8>(a);\n'
         '  if(a.unroll==16)return run<128,16>(a);\n'
         '  if(a.unroll==32)return run<128,32>(a);\n'
         '  if(a.unroll==64)return run<128,64>(a);',
         '''  if (a.ctas < 1 || a.ctas > 104 || (a.kind != "ddr" && a.kind != "hot") ||
      (a.mode != "formal" && a.mode != "diagnostic") || a.warmup < 0 || a.samples < 1)
    return 17;
  if (a.threads == 128) {
    switch (a.unroll) {
      case 4: return run<128,4>(a);
      case 8: return run<128,8>(a);
      case 16: return run<128,16>(a);
      case 32: return run<128,32>(a);
    }
  }
  if (a.threads == 256) {
    switch (a.unroll) {
      case 4: return run<256,4>(a);
      case 8: return run<256,8>(a);
      case 16: return run<256,16>(a);
      case 32: return run<256,32>(a);
    }
  }'''),
    ]
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError(f'Reference source no longer matches {before[:120]!r}')
        source = source.replace(before, after)
    SOURCE.write_text(source)
