# BB84 Quantum Key Distribution Simulator

A Python and Qiskit Aer simulation framework for the BB84 quantum key distribution (QKD) protocol, modelling the pipeline from qubit preparation and noisy channel simulation through CASCADE error correction, Toeplitz privacy amplification, analytical decoy-state / finite-key bounds, and AES-256-GCM message encryption.

> **Simulation / research project — not for production security.** This codebase simulates quantum channels in software using Qiskit Aer, uses Python's non-cryptographic `random` PRNG (Mersenne Twister) for bit/basis/seed generation, and models TCP network exchanges without an authenticated classical channel. Do not use it to protect real communications.

---

## Quick Start

```bash
pip install -r requirements.txt

# Analytical key-rate sweeps (no Qiskit simulation required)
python demo.py --analysis

# Single simulated BB84 run (20 km fibre, SNSPD preset, biased basis, post-hoc decoy analysis)
python demo.py --distance 20 --detector snspd --biased 0.9 --decoy --no-viz

# Intercept-resend eavesdropper simulation
python demo.py --distance 20 --detector snspd --eve --no-viz
```

---

## Architecture

### Software Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Quantum simulation | Qiskit + Qiskit Aer (`requirements.txt`) | Single-qubit BB84 circuit simulation with configurable noise models |
| Classical crypto | Python `cryptography` | HKDF-SHA256 key derivation and AES-256-GCM AEAD encryption |
| Networking (demo) | Python `socket` + length-prefixed JSON | Local/LAN TCP simulation harness for Alice/Bob process separation |
| Visualization | Matplotlib | 9-panel single-run dashboard (`qkd_dashboard.png`) + 4-panel sweep dashboard (`qkd_analysis.png`) |
| Numerical | NumPy | Numerical utilities and dashboard plotting |

### Modules

| File | Responsibility |
|------|---------------|
| `quantumconnectionprotocol.py` | Main `QuantumConnectionProtocol` orchestrator (local simulation and TCP Alice/Bob demo modes) |
| `noise_model.py` | Qiskit Aer noise presets and `ChannelModel` (Beer–Lambert fibre loss, detector efficiency, dark counts, optical misalignment) |
| `decoy_state.py` | `BiasedBasisSelector` and analytical three-intensity `DecoyProtocol` (Lo–Ma–Chen single-photon bounds + GLLP key rate) |
| `cascade.py` | Multi-pass CASCADE error correction with parity leakage and efficiency tracking (`f = leaked / (n * h(QBER))`) |
| `privacy_amplification.py` | GF(2) Toeplitz-matrix universal hashing with asymptotic and finite-key length calculations |
| `finite_key.py` | Hoeffding-inequality QBER upper bound and finite-key length/rate formulas (`eps_sec = eps_EC + eps_PA + eps_PE`) |
| `aes_encryption.py` | HKDF-SHA256 key derivation from QKD bitstrings + AES-256-GCM encryption/decryption |
| `key_rate_analysis.py` | Analytical sweeps over fibre distance, QBER, Eve interception rate, and `epsilon` |
| `visualization.py` | Matplotlib dashboard generators |
| `network.py` | Length-prefixed JSON TCP framing (`AliceServer` / `BobClient`) |
| `demo.py`, `run_alice.py`, `run_bob.py` | CLI entry points |

---

## Model & Methods

### 1. Fibre-Optic Channel Model (`noise_model.py`)

Three detector presets are provided:

| Preset | Detector Efficiency (`eta_det`) | Dark Count Prob. (`p_dark`) | Typical Regime |
|--------|---------------------------------|-----------------------------|----------------|
| `ingaas_spad` | 10% | `1e-6` | Standard telecom InGaAs SPAD |
| `snspd` | 93% | `1e-8` | High-efficiency superconducting nanowire detector |
| `si_spad` | 50% | `1e-5` | Short-range visible-wavelength SPAD |

Channel attenuation follows the Beer–Lambert law (`alpha = 0.2 dB/km` default):

```text
eta_channel = 10^(-alpha * L / 10)
eta         = eta_channel * eta_det
P(click)    = 1 - (1 - 2 * p_dark) * (1 - eta)
QBER        = (e_align * eta + p_dark) / (eta + 2 * p_dark)
```

In single-run simulation, `ChannelModel.loss_mask()` stochastically drops lost pulses before measurement, and `ChannelModel.build_noise_model()` maps `expected_qber` to an equivalent Qiskit Aer depolarizing + measurement error model.

### 2. Biased Basis Selection & Decoy-State Bounds (`decoy_state.py`)

- **Biased basis selection** (Lo, Chau, Ardehali, 2005): favouring the Z-basis (`p_z = 0.9`) increases expected sifting efficiency from `0.50` to `p_z^2 + (1 - p_z)^2 = 0.82`.
- **Three-intensity decoy-state analysis** (Hwang, 2003; Lo, Ma, Chen, 2005): computes analytical lower bounds on single-photon yield `Y_1` and upper bounds on single-photon error rate `e_1` for weak coherent pulses (`mu = 0.48`, `nu = 0.10`, vacuum `0`), feeding into the asymptotic GLLP rate formula.
- **Note on simulation scope:** In `QuantumConnectionProtocol.run_qkd()`, Qiskit simulates single-qubit BB84 circuits while `DecoyProtocol.estimate_from_channel()` computes the decoy-state bounds analytically from channel parameters post-hoc (multi-photon Fock states are not simulated pulse-by-pulse in Aer).

### 3. Error Correction, Privacy Amplification & Finite-Key Analysis

- **CASCADE (`cascade.py`)**: multi-pass parity reconciliation (`k_1 = 0.73 / QBER`, doubling per pass with recursive back-cascading) tracking exact parity bits leaked and efficiency `f = leaked / (n * h(QBER))`.
- **Finite-key bounds (`finite_key.py`)**: splits `epsilon_sec = eps_EC + eps_PA + eps_PE` equally and bounds true QBER using Hoeffding's inequality (`QBER_upper = QBER_obs + sqrt(ln(1 / eps_PE) / (2 * n_sample))`).
- **Privacy amplification (`privacy_amplification.py`)**: hashes reconciled bits over GF(2) using a random Toeplitz matrix and derives a 256-bit AES-GCM key via HKDF-SHA256 (`aes_encryption.py`).

---

## Analytical Benchmark Results

Verified directly from `decoy_state.py`, `finite_key.py`, and `key_rate_analysis.py` (`alpha = 0.2 dB/km`, `e_align = 1.5%`, `f_ec = 1.16`, `epsilon = 1e-10`, `N = 10^5` raw pulses for finite-key columns, `p_z = 0.9` for biased decoy):

### Key Rate vs. Fibre Distance (`ingaas_spad`: `eta_det = 10%`, `p_dark = 1e-6`)

| Distance | Ideal Single-Photon BB84 (asymp.) | WCP Decoy + Biased (asymp.) | Finite-Key BB84 (`N = 10^5`) | Finite-Key Biased (`N = 10^5`) |
|----------|-----------------------------------|-----------------------------|------------------------------|--------------------------------|
| 0 km | `3.79e-02` | `1.58e-02` | `9.91e-03` | `2.23e-02` |
| 50 km | `3.78e-03` | `1.55e-03` | `0` | `0` |
| 100 km | `3.73e-04` | `1.49e-04` | `0` | `0` |
| 150 km | `3.27e-05` | `9.49e-06` | `0` | `0` |
| 175 km | `7.38e-06` | `0` | `0` | `0` |

### Key Rate vs. Fibre Distance (`snspd`: `eta_det = 93%`, `p_dark = 1e-8`)

| Distance | Ideal Single-Photon BB84 (asymp.) | WCP Decoy + Biased (asymp.) | Finite-Key BB84 (`N = 10^5`) | Finite-Key Biased (`N = 10^5`) |
|----------|-----------------------------------|-----------------------------|------------------------------|--------------------------------|
| 0 km | `3.52e-01` | `1.59e-01` | `2.10e-01` | `3.69e-01` |
| 50 km | `3.52e-02` | `1.47e-02` | `8.67e-03` | `2.00e-02` |
| 100 km | `3.52e-03` | `1.45e-03` | `0` | `0` |
| 150 km | `3.52e-04` | `1.45e-04` | `0` | `0` |
| 200 km | `3.52e-05` | `1.44e-05` | `0` | `0` |
| 250 km | `3.47e-06` | `1.38e-06` | `0` | `0` |

*(Notes: "Ideal Single-Photon BB84" assumes 1 photon per pulse with `q = 0.5`; "WCP Decoy + Biased" models weak coherent pulses at `mu = 0.48`, where the single-photon fraction `mu * e^-mu ≈ 0.297` lowers raw rate per pulse relative to an ideal single-photon source while defending against PNS attacks. Finite-key rates drop to zero once the sifted block size at `N = 10^5` falls below the Hoeffding parameter-estimation threshold; larger block sizes such as `N = 10^7`–`10^9` extend finite-key range.)*

### QBER Tolerance (`f_ec = 1.16`, `q = 0.5`)

- **Theoretical Shannon limit (`f_ec = 1.0`, asymptotic):** ~11.0% QBER (`1 - 2*h(QBER) = 0`).
- **Practical EC efficiency (`f_ec = 1.16`, asymptotic):** ~9.7% QBER (`1 - 2.16*h(QBER) = 0`).
- **Finite-key (`N = 10^5`, `n_sifted = 50,000`, `epsilon = 1e-10`, `f_ec = 1.16`):** ~6.9% QBER.

### Intercept-Resend Eavesdropper Detection

An active intercept-resend attack on 100% of pulses introduces an expected `+25%` QBER (`0.5` wrong-basis probability x `0.5` bit-error probability), pushing observed QBER well past the 11% abort threshold and triggering an immediate protocol abort.

---

## Known Limitations & Simplifications

- **Simulated quantum channel:** Runs on Qiskit Aer rather than physical optical hardware; does not model phase drift, polarization mode dispersion, detector dead time, or afterpulsing.
- **Non-cryptographic PRNG:** Uses Python's `random` module for simulation convenience rather than `secrets` / OS CSPRNG.
- **Small interactive demo block sizes:** Interactive Qiskit runs (`~1,000`–`2,000` pulses, ~10–15 s per run) are far smaller than the minimum block size `N_min` needed for a positive composable finite-key length at `epsilon = 1e-10`. In `run_qkd()`, `finite_key_analysis()` reports the strict finite-key bound, while `amplify()` falls back to sizing from `observed_qber` (or minimum demo length) so the downstream AES-256-GCM demo can still execute.
- **Analytical decoy-state & simplified finite-key coupling:** `DecoyProtocol` evaluates asymptotic Lo–Ma–Chen bounds analytically rather than simulating multi-photon WCP states per circuit or implementing full finite-key decoy statistics (Lim et al., 2014).
- **Demo TCP mode (`run_alice.py` / `run_bob.py`):** Sends classical JSON qubit descriptions over unauthenticated TCP and transfers Alice's sifted key to Bob for local CASCADE reconciliation rather than performing interactive parity rounds over a MAC-authenticated classical channel.
- **No explicit error-verification hash tag:** Finite-key equations deduct `log2(2 / eps_EC)` for post-CASCADE verification, though the demo itself relies on CASCADE's internal diagnostic check rather than exchanging a universal-hash verification tag.

---

## References

1. Bennett, C.H. & Brassard, G. (1984). Quantum cryptography: Public key distribution and coin tossing. *Proc. IEEE ICCSSP*, 175–179.
2. Brassard, G. & Salvail, L. (1993). Secret-key reconciliation by public discussion. *EUROCRYPT '93*, LNCS 765, 410–423.
3. Hwang, W.-Y. (2003). Quantum key distribution with high loss: Toward global secure communication. *Phys. Rev. Lett.* 91, 057901.
4. Lo, H.-K., Ma, X. & Chen, K. (2005). Decoy state quantum key distribution. *Phys. Rev. Lett.* 94, 230504.
5. Ma, X., Qi, B., Zhao, Y. & Lo, H.-K. (2005). Practical decoy state for quantum key distribution. *Phys. Rev. A* 72, 012326.
6. Lo, H.-K., Chau, H.F. & Ardehali, M. (2005). Efficient quantum key distribution scheme and a proof of its unconditional security. *J. Cryptol.* 18, 133–165.
7. Tomamichel, M., Lim, C.C.W., Gisin, N. & Renner, R. (2012). Tight finite-key analysis for quantum cryptography. *Nature Communications* 3, 634.
8. Lim, C.C.W., Curty, M., Walenta, N., Xu, F. & Zbinden, H. (2014). Concise security bounds for practical decoy-state quantum key distribution. *Phys. Rev. A* 89, 022307.
9. Gottesman, D., Lo, H.-K., Lütkenhaus, N. & Preskill, J. (2004). Security of quantum key distribution with imperfect devices. *Quantum Inf. Comput.* 4, 325–360.
