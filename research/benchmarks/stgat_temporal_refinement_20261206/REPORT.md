# Fixed-capacity temporal refinement

Fixed temporal capacity: convolution then adaptive average pooling into 14 bins and fixed temporal convolution; strict window; 3 backbone seeds; equal target dates; exploratory reused 2026; six epochs
Frozen fixed-capacity ST-GAT; separate three backbone seeds, causal delayed RL, four configs selected on Jan-Aug aligned targets; three policy seeds averaged per config; same exact target dates Sep7-Nov24.

Trainable parameters: 4442; 30 backbone fits; 420 paired model/seed/lead cells; both evaluation periods.

split   holdout              tune         
model      base       rl     base       rl
window                                    
45      0.42249  0.42503  0.40977  0.41172
50      0.45137  0.45137  0.40659  0.40879
55      0.46960  0.47518  0.39841  0.40098
60      0.48835  0.49797  0.39231  0.39707
65      0.49645  0.50557  0.38864  0.39389
70      0.48936  0.50101  0.39341  0.39878
75      0.48987  0.49696  0.39255  0.39915
80      0.50152  0.51216  0.39341  0.39695
85      0.51368  0.51621  0.38962  0.39194
90      0.50811  0.51165  0.39280  0.39707

base: tuning-selected 45 days, tune 0.40977, holdout 0.42249; retrospective best 85 days, holdout 0.51368.
rl: tuning-selected 45 days, tune 0.41172, holdout 0.42503; retrospective best 85 days, holdout 0.51621.

Limitations: reused exploratory period, only 47 holdout records, overlapping targets across leads and seeds, fixed parameter count but varying temporal pooling resolution, no independent validation or formal equivalence test. RL has additional causal memory. No active model changes.
Artifacts: benchmark.json, rl_grid.json, metrics.csv, summary.csv, per-window seed checkpoints and prediction arrays.