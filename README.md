# Σ¹₁-completeness of exact infinite-round LOCC and depth beyond every hyperarithmetic bound

**Qian Peng and Peiwei Wu**  
December 27, 2026

[Paper](main.pdf) · [LaTeX source](main.tex) · [Exact finite checks](verify.py) · [MIT license](LICENSE)

## What the input specifies

A channel is given by its finite signature and a normalized Choi matrix over the Gaussian rationals. The parties may use public randomness and arbitrary real local parameters. They share no entanglement. One public split by one laboratory counts as a step. Distances use the full diamond norm.

Write **F** for channels implementable in bounded depth, **C** for the closure of F, and **S** for separable channels. The two infinite models ask different questions.

- **A** asks for one protocol with a public stopping time that is finite almost surely and whose terminal channel equals the target.
- **L** asks for convergence along common increasing readout depths of one growing protocol. Each readout is an alternative truncation. Continuing leaves the work registers intact.

## Results

Both membership problems are lightface Σ¹₁-complete, even for real rational separable bipartite channels of fixed dimensions promised to lie in C outside F. On the first reduction family both answers are positive exactly when the source tree has an infinite branch. In general **F ⊊ A ⊊ L ⊊ C ⊊ S**. Section 3 separates L from A with two input and two output qubits in total over the Gaussian rationals. A real rational example uses one input qubit and three output levels per party. In both cases a single binary protocol converges geometrically.

Even if a single convergent protocol is promised to exist, deciding A remains Σ¹₁-complete. Theorem 7 uses a second family for which convergence is unconditional. Together the two families show that membership in L outside A is complete for differences of two lightface analytic sets.

The main membership, difference and schedule classifications extend to finite measurements with a public outcome. Section 15 uses the local Bell measurement reduction of [Schmid, Rosset and Buscemi](https://doi.org/10.22331/q-2020-04-30-262) and a separate encoding for the answer on an infinite path. A real rational measurement on two qutrits with nine public answers separates L from A. Its largest effect rank is four. Proposition 15.3 shows why the simultaneous-zero obstruction needs this rank. The minimum rank for separation by any method is a separate question.

The existence of a hyperarithmetic upper bound on the depths required for errors 2⁻ʲ on some single protocol is Π¹₁-complete, even with the promise A outside F. On the first reduction family such a bound exists exactly when the source tree has a hyperarithmetic branch. One channel in A defeats every such schedule. Optimizing a fresh finite tree for each accuracy admits computable bounds.

On this family, for any oracle, the existence of a readout schedule computable from that oracle is equivalent to a branch bounded by a function computable from it (Lemma 8.2). A computable finite-list realization exists exactly when there is a computable branch (Proposition 9.2). A computable bound on a branch need not give a computable branch.

For each rational exponent 0 < θ ≤ 1, an exact realization with finite expectation of exp(c T^θ) for some c > 0 defines a Σ⁰₂-complete membership problem. The channel sets are strictly nested. In particular, finiteness of every polynomial moment in one realization need not give a finite exponential moment in any realization.

## Reading guide

| Sections | Question |
| --- | --- |
| 1–2 | Which protocols are allowed, and how can a law on public histories be encoded and compressed? |
| 3 | How can a single binary protocol converge to a channel that no almost surely terminating protocol realizes? |
| 4–6 | How can a finite list of terminals force the completion of a natural-number choice and the extraction of an infinite branch? |
| 7–8 | How can one prescribe all rational output blocks independently of the branch and recover a hyperarithmetic branch from deadlines? |
| 9 | Which stopping costs and computable presentations are possible? |
| 10–12 | What can be decided about finite implementation, closure, diamond distance and exact positive thresholds? |
| 13 | Which conclusions survive grouping the laboratories? |
| 14 | What if a single convergent protocol is already known to exist? |
| 15 | Which classifications transfer to local classical outputs or to a public POVM? |
| 16 | Which parts of the constructions are checked computationally? |

The proofs use the split geometry of [Aumann and Hart](https://doi.org/10.1007/BF02764940), the finite machine construction of [DFR](https://doi.org/10.5281/zenodo.25634536), and a growth estimate adapted from [Zyskind](https://hexagonmath.org/2612.03926). The schedule classification uses [Kleene and Spector–Gandy as presented by Moschovakis](https://www.math.ucla.edu/~ynm/papers/hyp.pdf). Section 11 gives an elementary bound for independent approximation. See [DFR](https://doi.org/10.5281/zenodo.25634244) and the [diamond-norm rate paper](https://github.com/diegoxfx/quantum-spin-preprints/tree/master/papers/diamond-rates) for sharper estimates.

## Reproduction

Run the following commands in this directory. The bibliography and diagram are part of the LaTeX source. Tectonic may download its usual TeX resources on the first run.

```sh
tectonic main.tex
python3 -I -B -W error verify.py
```

The verifier requires Python 3.8 or later and only the standard library. It needs no input files. On success it prints a line beginning with `PASS` and exits with status 0. Its counters record individual assertions and cached inputs, with no implication for the number of mathematical claims.

For both small channels the script sums the two exit series exactly in the physical basis. It checks the coefficient ranks, total Choi rank, coefficient field and joint reference marginal. It compares local splits and polynomial generators with direct calculations at selected parameters. The product-vector obstruction is proved in the paper. For the additional sink in Section 14 it checks the two auxiliary exit matrices and their joint coordinate moments before the local isometries. It also sums the nine public reference blocks on two qutrits, checks their normalization and tests the signed range equations. The six-coordinate test includes all 40 terminals and sample positive parameters. Further controls check the small-mean bound, including the possibility of a positive wait with zero scalar, rounding of the stage exponents, and representative variance, distance, threshold and grouping identities.

The one-counter illustration checks five periodic laws and four unfinished prefixes. For repeated choice 3 it reconstructs the residual completion for 224 graph labels and 1,688 matched flags, including the rational factors for 30 range isometries. The local inputs of dimensions 86 and 18 before padding apply only to this illustration.

The Bell checks contract all four real Pauli outcomes with a local Bell pair and verify the corrected map on each qubit matrix unit. The public-answer check tests a finite grid of distributions, including ties and zero weights. Exact elimination gives rank one for the origin block and rank four for each of the eight exit blocks.

The program does not build the full public measurement reduction, simulate a universal interpreter, perform real quantifier elimination, produce the no-schedule channel, or prove any infinite assertion. The martingale, effective selection, stopping, degree and norm arguments are analytic proofs in the paper.

## License

The manuscript (`main.tex` and `main.pdf`) is distributed under CC BY 4.0, and the verification script (`verify.py`) is released under the MIT License (see `LICENSE`).

## Author Contributions and Use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
