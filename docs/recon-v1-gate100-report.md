# recon v1, synthetic gate at 124 parts

The 3-view gate of [recon-v1-3view-ao-report.md](recon-v1-3view-ao-report.md), grown from 20 parts to 124. There are 100 in-grammar parts (v0's generator, seeds 3000..3099) and 24 out-of-grammar parts (seeds 9000..9023, `recon_v1 render --ood`). All run with the current defaults: 3 views, `--no-fd`, AO edges on, the robust noise scale and v1's correlated-residual scaling. Each part is recovered from its three photos alone. Errors are measured after the plate's quarter-turn symmetry.

**Headline.** In grammar: **52/100 within 1 mm [42, 62]**, 40/100 within 0.5 mm [31, 50], 60/100 topology [50, 69] (Wilson 95%). Given the right topology, 52/60 are within 1 mm [76, 93]. Out of grammar: 9/24 within 1 mm [21, 57], 10/24 topology. The first 20 seeds reproduce the published 15/20, 10/20, 16/20 exactly. The 80 new seeds score 37/80, 30/80 and 44/80. The 20-part gate was a favourable draw: its 75% at 1 mm sits at the top of the 100-part interval. Topology, not measurement, is what fails. The commonest error is a hole read as a counterbore or the reverse (19 parts). Once the topology is right, 87% of parts measure within 1 mm.

**σ.** The judge's Fisher σ are optimistic by a median 6× and do not rank the errors (Spearman ρ = −0.15). A single scale **c = 17.8**, fitted on the even seeds, covers 68% of the odd seeds' dimensions at 1σ′. The errors have heavy tails, so a 95% interval is ±6.72σ′; that covers 96% on the odd seeds. `recon_photo` now reports σ′ = 17.8 σ_F (`v1::SIGMA_SCALE`, `v1::SIGMA_K95`). The weak spot is the plate height: it comes back 0.18 mm low on average, and only 12% of heights fall within 1σ′.

**How the photos were made.** Synthetic photos are rendered with irys's OpenPBR scene kernel (`look::scene_gpu`), 2016×1512, 160 spp, with a JPEG camera model. The truth is a program in both sets, so every recovered dimension has an error. Out-of-grammar kinds, 4 parts each:
- `edge_hole`: a hole 0.6–1.2 mm from the plate's edge; the generator keeps a 1.5 mm margin.
- `overlap`: two holes of different radius cut into each other, making a keyhole.
- `diagonal`: a linear pattern at 20–70° to the edges.
- `circ_dense`: a circle of 7–8 holes of radius 1.6–2.2 mm.
- `unround`: every dimension of a v0 part moved off the 0.1 mm grid.
- `thick`: a 20–28 mm plate (the generator draws 6–18 mm) with 12–20 mm bosses.

**Machine.** The 24 out-of-grammar parts and seeds 3000..3011 ran on an Apple M4 Max (16 cores) under heavy other load (load average 30–45). Seeds 3012..3099 ran on `mew`: 24 cores, Linux, 6 gate processes with 4 rayon threads each. Release build, `--features gpu`. The times below mix both machines. On mew a part took a median 675 s per process, about 110 s of wall time per part across the six processes.

**Failures outside recon.** Four in-grammar parts (3030, 3031, 3040, 3075) end before recon: in one of their three photos the tag detector finds no tag36h11. These count as failures in every rate below.

Data: [recon-v1-gate100-report.json](recon-v1-gate100-report.json); [parts](recon-v1-gate100-parts.csv), [dimensions with σ](recon-v1-gate100-dims.csv), [worst-error CDF](recon-v1-gate100-cdf.csv). Regenerate with `python3 scripts/recon_gate_stats.py IG.json OOD.json --out docs/recon-v1-gate100`. Per-part reports and overlays are in `~/Developer/irys-assets/recon-v1-gate100/`.

## Pass rates (Wilson 95% intervals)

| set | n | ≤ 0.5 mm | ≤ 1 mm | topology | ≤ 1 mm given topology |
|---|---|---|---|---|---|
| in-grammar | 100 | 40/100 = 40% [31, 50] | 52/100 = 52% [42, 62] | 60/100 = 60% [50, 69] | 52/60 = 87% [76, 93] |
| out-of-grammar | 24 | 5/24 = 21% [9, 40] | 9/24 = 38% [21, 57] | 10/24 = 42% [24, 61] | 9/10 = 90% [60, 98] |
| all | 124 | 45/124 = 36% [28, 45] | 61/124 = 49% [41, 58] | 70/124 = 56% [48, 65] | 61/70 = 87% [77, 93] |

Out of grammar, by kind:

| kind | n | ≤ 0.5 mm | ≤ 1 mm | topology |
|---|---|---|---|---|
| circ_dense | 4 | 1 | 2 | 2 |
| diagonal | 4 | 2 | 2 | 2 |
| edge_hole | 4 | 1 | 1 | 1 |
| overlap | 4 | 0 | 0 | 0 |
| thick | 4 | 1 | 1 | 1 |
| unround | 4 | 0 | 3 | 4 |

## Worst-dimension error

Fraction of parts whose worst recovered dimension is within t (wrong topology counts as a miss).

| set | 0.1 mm | 0.2 mm | 0.3 mm | 0.5 mm | 0.75 mm | 1.0 mm | 1.5 mm | 2.0 mm | 3.0 mm | median (topology ok) | p90 (topology ok) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| in-grammar | 0% | 5% | 18% | 40% | 49% | 52% | 54% | 55% | 58% | 0.383 | 1.406 |
| out-of-grammar | 0% | 12% | 12% | 21% | 33% | 38% | 38% | 42% | 42% | 0.439 | 0.885 |
| all | 0% | 6% | 17% | 36% | 46% | 49% | 51% | 52% | 55% | 0.383 | 1.387 |

## |error| by feature and parameter (correct-topology parts, all sets)

| feature | parameter | n | median mm | p90 mm | max mm | > 0.5 mm |
|---|---|---|---|---|---|---|
| base | corner | 44 | 0.084 | 0.260 | 0.464 | 0 |
| base | height | 70 | 0.178 | 0.318 | 0.478 | 0 |
| base | w/d | 140 | 0.123 | 0.311 | 0.776 | 2 |
| boss | depth | 29 | 0.096 | 0.494 | 0.881 | 3 |
| boss | position | 58 | 0.132 | 0.444 | 1.701 | 6 |
| boss | radius | 29 | 0.137 | 0.442 | 0.558 | 1 |
| circular_holes | phase (arc mm) | 8 | 0.012 | 0.021 | 0.022 | 0 |
| circular_holes | position | 16 | 0.045 | 0.089 | 0.339 | 0 |
| circular_holes | radius | 16 | 0.019 | 0.078 | 0.118 | 0 |
| counterbore | depth | 22 | 0.228 | 0.780 | 3.700 | 3 |
| counterbore | position | 44 | 0.070 | 0.187 | 0.397 | 0 |
| counterbore | radius | 44 | 0.071 | 0.384 | 0.857 | 4 |
| hole | position | 74 | 0.060 | 0.178 | 0.406 | 0 |
| hole | radius | 37 | 0.038 | 0.338 | 0.581 | 2 |
| linear_holes | pitch | 20 | 0.022 | 0.099 | 0.208 | 0 |
| linear_holes | position | 20 | 0.064 | 0.131 | 0.190 | 0 |
| linear_holes | radius | 10 | 0.024 | 0.151 | 0.241 | 0 |
| slot | length | 29 | 0.304 | 2.454 | 8.038 | 11 |
| slot | position | 58 | 0.073 | 0.326 | 3.935 | 4 |
| slot | radius | 29 | 0.053 | 0.207 | 0.606 | 1 |

## Failure modes

Wrong topology, by kind (a part can show more than one):

| mode | parts |
|---|---|
| missed hole | 11 |
| counterbore→hole | 10 |
| extra hole | 10 |
| hole→counterbore | 9 |
| extra counterbore | 7 |
| corner sharp→fillet | 7 |
| extra boss | 5 |
| no result | 4 |
| missed slotx | 2 |
| counterbore→boss | 2 |
| missed linear×4 | 2 |
| missed boss | 2 |
| hole→linear×2 | 2 |
| linear×2→counterbore | 2 |
| hole→boss | 2 |
| circular×3→boss | 2 |
| hole→slotx | 2 |
| hole→sloty | 2 |
| circular×4→counterbore | 1 |
| linear×3→counterbore | 1 |
| counterbore→linear×2 | 1 |
| linear×4→counterbore | 1 |
| circular×3→hole | 1 |
| missed sloty | 1 |
| slotx→counterbore | 1 |
| boss→counterbore | 1 |
| missed linear×2 | 1 |
| circular×4→boss | 1 |
| extra linear×2 | 1 |
| circular×5→counterbore | 1 |
| counterbore→sloty | 1 |
| missed counterbore | 1 |
| circular×7→boss | 1 |
| extra slotx | 1 |
| extra sloty | 1 |

Height trades (plate height and a boss's off by > 0.2 mm in opposite directions, the boss top held): 1 of 70 correct-topology parts (seeds 3008); 0 of them miss 1 mm.
Plate height bias: mean -0.177 mm, median -0.178 mm, 91% recovered low (n = 70).

Correct topology but over 1 mm, the worst dimension:

| feature | parameter | parts |
|---|---|---|
| slot | length | 6 |
| counterbore | depth | 2 |
| boss | position | 1 |

## Time

Seconds per part (3 views): median 518, mean 676, p90 1385, max 2483; 23.3 h in all.

## σ calibration

Every recovered dimension on a correct-topology part against the σ the judge reports for it (√ of F⁻¹'s diagonal, with v1's correlated-residual scaling of σ_n already in). Fit on the even seeds (440 dimensions), validated on the odd (347).

Median |error| / σ: 6.0. Spearman rank correlation of |error| with σ: -0.15.

| σ | split | n | within 1σ | within 2σ |
|---|---|---|---|---|
| judge (raw) | fit | 440 | 71/440 = 16% [13, 20] | 128/440 = 29% [25, 34] |
| judge (raw) | validate | 347 | 66/347 = 19% [15, 23] | 105/347 = 30% [26, 35] |
| scaled, c = 17.8 | fit | 440 | 300/440 = 68% [64, 72] | 345/440 = 78% [74, 82] |
| scaled, c = 17.8 | validate | 347 | 236/347 = 68% [63, 73] | 274/347 = 79% [74, 83] |
| scaled + floor (Gaussian ML), c = 0.0, b = 0.479 mm | fit | 440 | 424/440 = 96% [94, 98] | 435/440 = 99% [97, 100] |
| scaled + floor (Gaussian ML), c = 0.0, b = 0.479 mm | validate | 347 | 323/347 = 93% [90, 95] | 340/347 = 98% [96, 99] |
| per-class floor, c = 1.0 | fit | 440 | 305/440 = 69% [65, 73] | 397/440 = 90% [87, 93] |
| per-class floor, c = 1.0 | validate | 347 | 216/347 = 62% [57, 67] | 291/347 = 84% [80, 87] |

Per-class floors b (mm): corner 0.117, depth 0.202, height 0.233, length 0.303, phase (arc mm) 0.000, pitch 0.014, position 0.104, radius 0.106, w/d 0.193.
95% intervals with the fitted multiplier (fit): scaled ±6.72σ' 418/440 = 95% [93, 97]; per-class ±2.98σ' 418/440 = 95% [93, 97].
95% intervals with the fitted multiplier (validate): scaled ±6.72σ' 334/347 = 96% [94, 98]; per-class ±2.98σ' 317/347 = 91% [88, 94].

Target: 68% and 95%. Scale c bootstrap 95% over fitting parts: [12.7, 21.8].
Dimensions of one part share a fit, so the intervals on coverage are narrower than the evidence; read them as per-dimension rates.

Validation coverage at 1σ / 2σ by parameter (corrected σ):

| parameter | n | scaled | per-class floor |
|---|---|---|---|
| corner | 21 | 62% / 86% | 52% / 76% |
| depth | 20 | 95% / 95% | 45% / 80% |
| height | 33 | 12% / 21% | 67% / 97% |
| length | 13 | 62% / 77% | 38% / 54% |
| phase (arc mm) | 5 | 100% / 100% | 80% / 100% |
| pitch | 8 | 100% / 100% | 50% / 88% |
| position | 112 | 90% / 96% | 67% / 79% |
| radius | 69 | 81% / 94% | 58% / 83% |
| w/d | 66 | 33% / 52% | 70% / 95% |
