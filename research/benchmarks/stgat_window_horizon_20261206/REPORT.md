# ST-GAT temporal window and horizon benchmark

Same exact target dates for every lead: Jan7-Aug31 and Sep7-Nov24. Causal delayed rewards. 4 RL configurations, 3 seeds. Selected on aligned tuning, evaluated on reused exploratory period. Strict backbone window; RL has additional memory.

14 windows (1,2,3,4,5,7,10,14,21,28,35,45,60,90), seven exact daily leads, 98 cells each for frozen ST-GAT and RL. Backbone uses one seed and six epochs; RL three seeds, four settings per cell. Same target dates and event denominators for all leads. No Poisson component.

Mean of exact-lead K10/K20 capture objectives:

split   holdout              tune         
model      base       rl     base       rl
window                                    
1       0.14438  0.41337  0.16007  0.34505
2       0.17173  0.40426  0.20623  0.36044
3       0.20517  0.39362  0.24212  0.35495
4       0.22948  0.37690  0.26154  0.34139
5       0.23252  0.36778  0.28168  0.34212
7       0.24924  0.35410  0.31209  0.33846
10      0.30851  0.34650  0.33590  0.35531
14      0.36170  0.36474  0.34945  0.35348
21      0.39362  0.39058  0.36557  0.36703
28      0.40426  0.41033  0.37839  0.38022
35      0.42097  0.42249  0.37509  0.37766
45      0.42097  0.42401  0.40330  0.40256
60      0.50000  0.50760  0.39560  0.39890
90      0.49088  0.49392  0.39048  0.39341

base: tuning-selected window 45 (tune=0.40330, holdout=0.42097); retrospective holdout best 60 (0.50000).
rl: tuning-selected window 45 (tune=0.40256, holdout=0.42401); retrospective holdout best 60 (0.50760).

Limitations: repeated exploratory holdout, one backbone seed, no uncertainty intervals, graph and rolling features differ from older 14-day model; longer window also increases temporal convolution parameter count. RL uses additional causal history, so short backbone window is not total system memory. Seven leads use common outcomes and are not independent. No model promotion. Need multi-seed and new chronological validation before claiming an optimum.

Artifacts: benchmark.json, aligned_grid.json, aligned_metrics.csv, aligned_summary.csv, per-window predictions and checkpoints.