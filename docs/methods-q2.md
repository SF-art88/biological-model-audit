# Q2 · Conditional score–target association

**Question.** Among measured, in-scope subjects, does a frozen score vary with a target within groups sharing the recorded outcome and provenance? The null is conditional independence in this selected population. The test assumes joint exchangeability of scores within the retained cells, conditional on target values, masks, cell labels and the information used to rank scores. Repeated subjects, selection that depends on the observed relationship, and unrecorded structure can invalidate this assumption. A rejection does not identify the direction of association, establish causation, or show that the predictor uses the measured process.

## Inputs and scale

Pass the shared metadata and long predictions tables to `run_q2(metadata, predictions, config)`. Only the external sample roster enters the score transformation. Each model must have one finite native scalar score for every external subject. A probability, margin or other fixed real-valued score can be used. Higher scores have positive orientation by default. Set `score_orientation` to a dictionary of model names and signs (+1 or −1) to align native score directions before ranking.

For model-specific external roster size $N$, the normal score is $x_i=\Phi^{-1}[(r_i-1/2)/N]$ using ascending average ranks for ties. All external subjects contribute to this transformation, including subjects subsequently excluded for missing provenance or missing or out-of-scope target measurements. Targets retain their prespecified analytical scale. Conditional cells are the cross-classification of `outcome` and `cohort`.

| Target type | Coding |
| --- | --- |
| Continuous | A finite value or missing. Supply any assay transformation as part of preparing the target. |
| Binary | 0 and 1, or two declared `levels` in bank order. |
| Ordinal | Declare ordered `levels`. Numerical labels retain their numerical spacing. For text labels, supply a matching `codes` list of finite, strictly increasing values. The distance between codes affects this analysis. |

An optional target `scope` identifies a Boolean or 0/1 metadata column. Scope is applied before target availability. Unordered multicategory and time-to-event targets have no Q2 method in the manuscript. Unknown provenance excludes a row from the permutation cells. A scientifically meaningful recorded category can be supplied explicitly if its exchangeability assumption is defensible.

## Omnibus statistic

The specification follows manuscript §2.3.2, Equation (4), and Supplementary Table S4A. Let $n$ be the number of retained subjects and $J$ the number of occupied cells. Centring and residual sums of squares are within cells. The three nonconstant natural-cubic-spline columns of $x$ use knots at the 0.05, 0.35, 0.65 and 0.95 standard-normal quantiles. Centre the columns within cells, scale nonzero columns to unit Euclidean norm, and use SVD to obtain the orthonormal basis $U$. Singular values above $100\epsilon\max(n,3)\sigma_{\max}$ count toward the rank.

| Statistic | Calculation and eligibility |
| --- | --- |
| M · mean | Squared projection of centred target values on the permuted rows of $U$. Requires spline rank 3, $n-J-3\ge1$ and positive within-cell target variation. |
| L · linear | Sum of $(m-1)r^2$ across cells, correlating the permuted score and fixed target. Requires cell size $m\ge3$ and positive variation in both variables. |
| V · scale | The M projection applied to centred, standardised absolute target residuals. Divide absolute residuals by the within-cell target RMS, assigning zero in constant cells, then centre again within each cell. Requires M eligibility, residual variation after this second centring and a continuous or numerically coded ordinal target. |
| K · kernel | Double-centre Gaussian kernels of score and target using the median strictly positive marginal pairwise distance as bandwidth. Within each eligible cell, take the Frobenius inner product of the score kernel permuted on both axes and the fixed target kernel. Multiply by $w=(m-1)/(\mathrm{tr}(G)\mathrm{tr}(H))$ and sum. Requires $m\ge6$, both bandwidths and positive centred traces. |
| Q · quadratic | Sum of $(m-1)r^2$ correlating the **squared normal score** and target within each cell. Square the score before centring. Requires $m\ge5$, at least three distinct scores, and positive variation in squared score and target. |

Eligibility, bandwidths and scales remain fixed across allocations. K includes the invariant shift $D=\sum_c w_c\lVert G_c\rVert_F\lVert H_c\rVert_F$. The rounding scale is the larger of one and the within-cell residual sum of squares for M or V, the sum of eligible $(m-1)$ for L or Q, and $2D$ for K. Divide by this scale times $2^{-32}$ (M, L, V) or $2^{-40}$ (K, Q) and round to the nearest even integer at ties. Statistics and shift use float64.

## Reference and family

Permute scores within cells while holding targets fixed. With up to 10,000 distinct score allocations, enumerate the orbit exactly, accounting for ties. Otherwise, include the observed row and 9,999 sampled within-cell permutations. Sample with replacement and retain identity draws. All active components share every allocation. The observed assignment is always row zero in the exported reference.

For each component and allocation, count reference values greater than or equal to its quantized statistic. Take the minimum count over active components for each allocation. The raw omnibus $P$ is the proportion of reference minima less than or equal to the observed minimum. Ties are included in both stages. The reported `reference_floor` is the smallest calibrated $P$ attainable in this reference. It can exceed $1/L$, where $L$ is the reference size.

Holm adjustment spans the complete, prespecified list of targets **separately for each model**, at 0.05. Structurally untestable family members retain a placeholder of one in the adjustment and a missing raw $P$. A computational failure leaves the whole model family undecided. Exact integer-count fractions determine the Holm decisions. Component-specific tail proportions are diagnostics of the omnibus statistic.

## Outputs and reproducibility

| Table | Contents |
| --- | --- |
| `tests` | Full roster, in-scope, measured and selected counts, occupied cells, spline rank and residual degrees of freedom, active components, shifted-kernel constant, reference mode and size, numerator, attained floor, raw and Holm-adjusted $P$, decision, error and family status. |
| `components` | Active flag, scale and rounding precision for each component. Active components also report the observed statistic (including the shift for K), quantized integer, inclusive tail count and component tail proportion. |
| `ranked_scores` | Sample, model, orientation and roster-normalised score before any mask. |
| `cells` | Measured, in-scope subjects with known provenance, counted by model, target, outcome and provenance. |
| `reference` | Optional full allocation table of quantized component statistics and minimum tail counts. Enable `return_reference` to retain it. |

Each test starts a PCG64 stream from the configured `seed` (default 0). A fixed sort on sample identifiers makes input file order immaterial. Cells are ordered by their first sorted subject. Within each sampled cell, sorting random uniforms generates the permutations in batches of 500. Reusing the starting seed across targets is compatible with Holm. Original application run seeds are unnecessary for the estimand and can produce different Monte Carlo counts. The `n_permutations` option changes the number of sampled draws only. Always record reductions used for a quick run, since they can make the intended Holm thresholds unattainable.

For exact reproduction of a saved Monte Carlo campaign, `per_test_seeds` accepts a nested mapping from model name to target name to an unsigned 128-bit integer. Missing entries use the common `seed`. The `tests.seed` column records the effective integer in decimal text. Historical two-word stream entropy can be reconstructed as `low_word + 2**64 * high_word`. For the archived application’s hexadecimal action keys the equivalent conversion is `int.from_bytes(bytes.fromhex(key)[:16], "little")`. The score roster, target scale, masks, sample ordering and exchangeability cells must also match.

The earlier component implementation called L “I”, treated numerical ordinal measurements as continuous inputs and used an exploratory 0.025 family threshold. This release uses the final component names, ordinal eligibility, family size and 0.05 threshold. A constant floating-point cell is assigned an exactly zero residual to prevent arithmetic roundoff from creating apparent variation. Different floating-point libraries can occasionally place values on opposite sides of a rounding boundary.

The Gaussian null experiment in Supplementary Table S4B can be run for a freely supplied fixed geometry using `simulate_q2_null` in `biological_model_audit.q2`. Provide cell sizes in decreasing order, the independent measurement probability (1 or 0.6 in the paper), a seed, the replicate count and the Monte Carlo reference size. Default settings give 6,000 independent cohorts and 9,999 sampled permutations per replicate whenever exact enumeration is unavailable. In each cell, score and target errors are independent standard normals. Cell $c$, numbered from zero, has target mean $0.25[c-(J-1)/2]$. The output records the raw $P$ and rejection status of each replicate. Average `reject` across all replicates to estimate the marginal rejection rate. The study-specific occupancy vectors are excluded from the release.
