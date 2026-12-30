# Design freeze, 2026-12-30 (before any London test home or any non-London victim was opened)
Decided on London design homes only (lcl_seen):
- working variable u = log(x + 0.05 * published level); population prior = weekly release profile + hour-of-day bias and spread + stationary correlation
- stage 1: iterated smoothing, Gauss-Newton with annealed observation noise
- restarts: 2 extra solves with perturbed prior and releases, averaged, only where they lower the validation error of stage 1 (dev.py, London validation homes, seed 0: Chronos-Bolt 0.316 -> 0.284 yes; DLinear, MLP, PatchTST, TTM no)
- stage 2: one refiner per data set, trained only on inversions of DLinear and MLP (several release lengths and rounding steps)
- stage 3: second smoothing around the refined estimate, prior width factor 1
- no per-forecaster tuning; D = 28 releases, published values rounded to 10 Wh, context 168 h (TTM 512 h)
Primary metric: NMAE over the 816 h read by the forecaster in the last 34 days. Secondary: within-day shape correlation, peak-hour hit rate.

Amendment 14:05, before any Chronos-Bolt test result existed: the restart rule was first a threshold on the validation z spread (1.5). On 8 validation homes that statistic was too noisy (1.43 against 1.82 on 16 homes), so the choice is now made by validation error.

Defense, 16:55. The first design (causal Gaussian rate-distortion release, class WaterFill) was scored on the 100 London test homes of split 0 with DLinear. It was best where the utility loss was small but lost to weekly hold and to a profile codebook where the loss was larger.
The defense was then redesigned on London design homes only (t_def2.py, t_def3.py, t_few.py, t_few2.py: useful-part release, bit-metered release, few-numbers release). Chosen: FewNumbers (r numbers every w days).
All reported defense comparisons use homes that no defense had been scored on: London splits 1 and 2, and Spain. WaterFill stays in the comparison as "Gaussian channel".
Also fixed at this point: the attack on noise-free variants of WaterFill assumed noise that was not there, which made them look safer than they are. Those variants are not reported.
