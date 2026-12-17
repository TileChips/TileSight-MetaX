# 051_lerp_s1_d1 compiled FMA candidate

Original prediction 44.503227866 us; candidate 40.257286605 us; retained native MCPTI core P50 37.888000000 us. APE 17.459955% -> 6.253396% (improved).

Full source IR, math expression, launch, addresses and all non-contracted work remain. Only uniquely used, compiler-allowed mul+add/sub proven fused in byte-matched machine code are projected to one FMA issue. All official configuration/cost-policy bytes equal current. This is a nonblind engineering candidate, not physical timing certification or numeric cost calibration.

17 cases were batch-frozen before first analyze. Actual independent process replay compared all five complete scientific JSON files and hashes. This package is not published. Shared full source and unchanged runtime dependencies are declared in shared_model_closure.json; raw original MCPTI files are declared links, not new samples.
