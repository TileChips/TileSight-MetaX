# 039_gelu_tanh_s1_d2 compiled FMA candidate

Original prediction 224.495809183 us; candidate 220.069027883 us; retained native MCPTI core P50 166.400000000 us. APE 34.913347% -> 32.253022% (improved).

Full source IR, math expression, launch, addresses and all non-contracted work remain. Only uniquely used, compiler-allowed mul+add/sub proven fused in byte-matched machine code are projected to one FMA issue. All official configuration/cost-policy bytes equal current. This is a nonblind engineering candidate, not physical timing certification or numeric cost calibration.

17 cases were batch-frozen before first analyze. Actual independent process replay compared all five complete scientific JSON files and hashes. This package is not published. Shared full source and unchanged runtime dependencies are declared in shared_model_closure.json; raw original MCPTI files are declared links, not new samples.
