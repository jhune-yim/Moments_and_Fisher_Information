# What can moments tell us about Fisher information?

[Read the "moments_and_Fisher_information" (PDF, 29 pages)](./moments_and_Fisher_information.pdf) · [LaTeX source](./moments_and_Fisher_information.tex) · [Verification script](./verify.py) · [Reference output](./verification.txt)

If the mean and variance of a measurement stay constant as a parameter changes, could the measurement still carry **all** the Fisher information about that parameter?

Consider two bags of tickets. One holds equal numbers of −1 and +1. The other holds −2, 0 and +2 in the proportions 1:6:1. Both bags have mean zero and variance one. Yet a single ticket tells you which bag it came from. Just check whether the number is odd.

In **Example 2.5**, the parameter controls the probability of choosing the first bag. One instrument reports a ticket from the chosen bag. A second instrument chooses its bag by an independent fair coin. The first reading retains all the Fisher information and the second retains none. Their means and variances agree at every parameter value.

The example extends to any prescribed finite number of moments. Within one experiment, the recording rule can be varied so that those moments still agree while the fraction of information retained at a fixed parameter value ranges from zero to one.

## What can a better feature recover?

This expository paper compares two decisions. What should we record, and which functions of the recorded data should we use for estimation?

At a regular parameter value, let $S$ be the score of the full observation and let $U$ be a fixed vector of recorded features. Theorem 2.1 gives the following ordering of information matrices.

$$
0 \preceq M \preceq F_U \preceq F.
$$

- $F$ is the Fisher information in the full observation.
- $F_U$ is the Fisher information in the recorded statistic. Its score is the conditional expectation of $S$ given $U$.
- $M$ is the covariance of the best linear prediction of $S$ from the centered features.

The gap $F_U-M$ measures what a nonlinear function of the reading could recover. The gap $F-F_U$ measures what the recording itself discarded. In the ticket example, adding an odd-ticket indicator closes the first gap. No transformation of a ticket can undo the independent coin flip.

## Reading guide

Page numbers refer to the [included PDF](./moments_and_Fisher_information.pdf).

| Question | Where to start |
| --- | --- |
| How do the two losses arise in the same experiment? | Theorem 2.1 and Example 2.2, pp. 3–4 |
| How much does one more feature add? | Corollary 2.3, p. 5 |
| How can we match moments of higher order? | Example 2.5, pp. 7–8 |
| What changes when a nuisance parameter is unknown? | Proposition 2.6, p. 9 |
| What does a moment matrix reveal about the support? | Section 3, p. 11 |
| Can moments identify a Gaussian mixture yet yield an inefficient estimator? | Section 4, p. 14 |
| When does covariance give the Fisher metric? | Sections 5–6, pp. 17–20 |
| What can the output of a fixed attention head detect? | Section 7, p. 21, and Appendix C, p. 26 |
| How should we choose what to record? | Section 8, p. 23 |

Appendices A and B develop the algebraic and geometric background, including projective closure and the toric interpretation of the Fisher metric. The attention example holds the keys and values fixed and studies how the output changes with the query.

## Reproduce the calculations

Run the following command from the repository root with Python 3.9 or later.

```sh
python3 -B verify.py
```

The script uses only the Python standard library. It requires no external data or model weights. A successful run prints 19 lines marked `PASS`, interspersed with numerical results. The [reference output](./verification.txt) includes the Gaussian mixture efficiency ratios and the effect of numerical rank tolerance on the attention calculation. The checks cover selected examples, including 495 exact cases for the ticket construction and related calculations.

## Build the PDF

The paper uses the standard AMS `amsart` class. With a full TeX Live installation, run the following command from the repository root.

```sh
latexmk -norc -pdf -outdir=build -interaction=nonstopmode -halt-on-error moments_and_Fisher_information.tex
```

The result is `build/moments_and_Fisher_information.pdf`. Both TikZ figures and the bibliography are embedded in [moments_and_Fisher_information.tex](./moments_and_Fisher_information.tex). The build needs neither BibTeX nor Python.
