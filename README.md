# Quantifying the Computational Tradeoff Between Belief-Propagation and Look-up Table (LUT) Syndrome Decoding in the Concatenated 7-Qubit Steane Code.
We benchmark the logical error rate, decoder runtime, and scalability of the soft-decision Belief-Propagation (BP) (Phys. Rev. A, 2006; [arXiv:1009.0416](https://arxiv.org/abs/quant-ph/0606126)) and hard-decision Look-Up Table (LUT) Syndrome decoders in the [[7, 1, 3]] Steane Code up to a concatenation depth of 3.
**Status**: Results are currently inaccurate, with writing in progress for sections independent of results.

## Motivations
Decoders identify where errors may have occurred in a quantum system based on syndrome measurements, making them crucial in the process of quantum error correction (QEC). Each decoder has different structures that ultimately affect performance once integrated into physical hardware. For a given QEC code, certain decoders may be favorable over others because of these tradeoffs and the code's unique specialization, making benchmarking valuable in choosing the most effective decoder. For the [[7, 1, 3]] Steane Code, BP decoding and LUT Syndrome decoding are typically used due to their threshold / logical error suppression and speed respectively. However, how these decoders compare as concatenation levels increase, thus increasing complexity of the circuit, remains unknown, especially when flag and ancilla qubits are introduced. Thus, quantifying their differences and benchmarking their performance becomes crucial for deciding which decoder is favorable in these situations.

## Methodology


## Results
W.I.P.

## Quick Start


## Repository Layout


## References
1. Poulin, D. (2006). Optimal and efficient decoding of concatenated quantum block codes (quant-ph/0606126v2). arXiv. https://doi.org/10.1103/PhysRevA.74.052333
