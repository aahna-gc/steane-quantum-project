# Quantifying the Computational Tradeoff Between Belief-Propagation and Look-up Table (LUT) Syndrome Decoding in the Concatenated 7-Qubit Steane Code
We benchmark the logical error rate, decoder runtime, and scalability of the soft-decision Belief-Propagation (BP) (Phys. Rev. A, 2006; [arXiv:1009.0416](https://arxiv.org/abs/quant-ph/0606126)) and hard-decision Look-Up Table (LUT) Syndrome decoders in the [[7, 1, 3]] Steane Code up to a concatenation depth of 3 using Stim.

> Status: Results are currently inaccurate, with writing in progress for sections independent of results.

## Motivations
Decoders identify where errors may have occurred in a quantum system based on syndrome measurements, making them crucial in the process of quantum error correction (QEC). Each decoder has different structures that ultimately affect performance once integrated into physical hardware. For a given QEC code, certain decoders may be favorable over others because of these tradeoffs and the code's unique specialization, making benchmarking valuable in choosing the most effective decoder. 

For the [[7, 1, 3]] Steane Code, BP decoding and LUT Syndrome decoding are typically used due to their threshold / logical error suppression and speed respectively. However, how these decoders compare as concatenation levels increase, thus increasing complexity of the circuit, remains unknown, especially when flag and ancilla qubits are introduced. Thus, quantifying their differences and benchmarking their performance becomes crucial for deciding which decoder is favorable in these situations.

## Methodology
### The Circuit
We constructed the [[7, 1, 3]] Steane Code using 6 flag qubits and 6 ancilla qubits, with 3 of each being allocated to X stabilizers and Z stabilizers. With this, we allow for fault-tolerence, parallelization, and increase execution rate despite increasing qubit overhead.

For higher fault-tolerance, concatenation was constructed recursively using hierarchal mapping. This process was done using a series of gadgets which expanded all operations according to lower level logical states. These gadgets rely on three core mechanisms:

1.  **Context and State Tracking** - Maintains measurement records of the output circuit, measurement count, scratch-block allocation, and, for each block, the expected syndromes and Pauli frame.
2.  **Logical Gate Expansion and Concatenation** - Creates transversal logical operations according to previous logical blocks, followed by a syndrome round after each gate.
3.  **Syndrome Extraction and Measurement** - Records stabilizer, flag, and logical measurements for decoders to identify and correct errors after the circuit is run.

> More details and actual code can be found in [steane_code/level1_steane.py](steane_code/level1_steane.py) and [steane_code/recursive_model.py](steane_code/recursive_model.py).

---

### Noise
We injected circuit-level noise into our Steane circuit. With circuit-level noise, we were able to simulate idle, single-qubit gate, two-qubit gate, measurement, and reset errors, which are more realistic and comparable to real-life when compared to a phenomenological noise model.

* Noise was injected after an idealized circuit was already constructed. This allowed for isolation of potential errors in the idealized code and thus made debugging easier.

> More details and actual code can be found in [steane_code/noise.py](steane_code/noise.py).

---

### Look-Up Table (LUT) Syndrome Decoding
We constructed a LUT based on the Hamming(7,4) Code using two independent stages to correct for both bit-flip and phase-flip errors. 
1. **Stage X (Bit-Flip Errors)** - Z-stabilizer bit syndrome measurements are compared to the Hamming(7,4) syndrome table to guess which data qubit may have suffered an X error.
2. **Stage Z (Phase-Flip Errors)** - X-stabilizer bit syndrome measurements are compared in the same table to guess which data qubit may have suffered a Z error.

Concatenation uses the same syndrome table, but applies the process recursively. Each group of 7 measured bits is corrected with the Hamming table and is reduced to one hard logical bit, level by level, with the top level subsequently being decoded exactly like level 1.

> More details and actual code can be found in [hard_decoder/hard_decision_decoder.py](hard_decoder/hard_decision_decoder.py) and [hard_decoder/concatenated_hard_decoder.py](hard_decoder/concatenated_hard_decoder.py).

---

### Belief-Propagation (BP) Decoding
We implemented flat-BP, which converts the conventional Tanner graph into matrices and Bayes' Theorem into log space to use addition instead of multiplication. Thus, we retain uncertainty regarding possible errors instead of reducing each decoding decision to a single most likely error.

* Further concatenation used the same flat-BP decoder, which meant that our BP-decoder did not have to be altered as concatenation depth increased.

> More details and actual code can be found in [soft-decoder/message_passing_decoder.py](soft-decoder/message_passing_decoder.py).

## Results
W.I.P.

## Quick Start
**Initial Setup:**
```
git clone https://github.com/aahna-gc/steane-quantum-project.git
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
**LUT Syndrome Decoder:**
```

```
**BP Decoder:**
```

```

## Repository Layout
```
.
├── final data
│   ├── level1_error_rate_results.csv       BP benchmarks (1)     
│   ├── level1_hard_decoded_results.csv     LUT benchmarks (1)
│   └── softmsg_level1_decoded_results.csv  BP benchmarks (2)
├── hard_decoder
│   ├── concatenated_hard_decoder.py        concatenated LUT decoder
│   ├── hard_decision_decoder_l2.py         run of concatenated LUT decoder at level 2
│   ├── hard_decision_decoder_l3.py         run of concatenated LUT decoder at level 3
│   ├── hard_decision_decoder.py            LUT decoder
│   ├── level2_hard_decoded_results.csv     LUT benchmarks (2)
│   └── level3_hard_decoded_results.csv     LUT benchmarks (3)
├── README.md
├── soft-decoder
│   ├── message_passing_decoder.py          flat-BP decoder
│   ├── run_experiment.py                   run of the BP decoder
│   ├── soft_decoder.py                     
│   ├── test_level1_decoded_rates.py        
│   └── test_level1.py
├── steane_code
│   ├── benchmarks_l1.py                    check of Steane Code at level 1
│   ├── benchmarks_l2.py                    check of Steane Code at level 2
│   ├── benchmarks_l3.py                    check of Steane Code at level 3
│   ├── level1_steane.py                    [[7, 1, 3]] Steane Code
│   ├── noise.py                            circuit-level noise implementation
│   ├── recursive_model.py                  concatenation of Steane Code
│   ├── soft_noise_helpers.py
│   ├── test_error_rates_soft.py
│   └── test_level1.py
├── test_soft_decoder_utils.py          
└── test_steane_syndrome_detector.py
```
Environment: Python 3.13.9, Stim 1.16.0

## References
1. Poulin, D. (2006). Optimal and efficient decoding of concatenated quantum block codes (quant-ph/0606126v2). arXiv. https://doi.org/10.1103/PhysRevA.74.052333
2. [Stim](https://github.com/quantumlib/stim) documentation.
3. 
