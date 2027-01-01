---
title: "Shipping Secrets in the Post-AI Age: Confidential Computing, ZKPs, and Encrypted Execution"
date: 2026-12-31 18:00:00 -0800
categories: [Systems, Security]
tags: [confidential-computing, tee, tdx, sev-snp, blackwell, zkp, zkvm, fhe, security, reverse-engineering]
mermaid: true
math: true
---

{% include katex.html %}

A stripped 40 MB C++ binary used to buy a software vendor years of practical breathing room. Ship an edge inference runtime, a proprietary routing daemon, or a closed accelerator compiler blob, and anyone trying to steal your heuristics had to live inside IDA Pro or Ghidra for weeks: rebuilding structs from raw pointer offsets, tracing vtables by hand, and untangling flattened state machines across unnamed functions. That barrier was never cryptographic security. It was labor friction.

That friction is gone.

Wire an LLM agent into Ghidra or Binary Ninja over a Model Context Protocol harness like `GhidraMCP`,[^1] pair it with specialized decompilation models such as `LLM4Decompile`[^2] or `ReCopilot`,[^3] and aim it at a binary compiled with `strip --strip-all`. Within minutes, the agent clusters call graphs around `.rodata` error strings, infers struct layouts from field offsets, renames hundreds of subroutines from control flow, lifts vectorized math loops into clean Python or C, and hands back your pricing schedule, license check, or custom quantization heuristic in plain English. In [Hacking by Breaking: Five Strategies to Reverse Engineer Opaque Compilers]({% post_url 2026-10-28-hacking-by-breaking-compiler-frameworks %}), I showed how assertion strings, `LD_PRELOAD` shims, `.eh_frame` unwind tables, and in-memory IR scrapers already dismantle closed compiler blobs without AI. Agentic decompilers simply collapsed the cost of turning disassembly back into maintainable source from weeks to an afternoon.

Stop treating a stripped ELF or Mach-O binary as a vault. Once cleartext machine code or plaintext model weights land on hardware controlled by a competitor, assume they will be read.

That leaves exactly two defense layers. Either remove cleartext code, weights, and execution state from untrusted machines entirely using hardware or cryptographic trust boundaries (this post), or harden the native binary through compiler obfuscation when offline operation, latency, or product constraints force execution onto untrusted client silicon (Part 2, [Compiler Obfuscation Against AI Reverse Engineering]({% post_url 2026-12-31-compiler-obfuscation-against-ai-reverse-engineering %})).

The three major encrypted-execution paradigms sit on completely different trust assumptions and cost curves:

```mermaid
flowchart TD
    subgraph TEE["1. Cloud CPU + GPU TEE (TDX / SEV-SNP + Blackwell TEE-I/O)"]
        T1["Attested Guest VM + GPU HBM (Plaintext Inside Silicon Die)"]
        T2["Hardware Encrypted DRAM, PCIe IDE, and NVLink (AES-XTS / AES-GCM-256)"]
        T3["Untrusted Cloud Hypervisor and Host OS (Sees Ciphertext and Access Timing)"]
        T1 -->|"DCAP + SPDM Remote Attestation"| T2
        T2 -->|"Blocked by MKTME / RMP / TDISP"| T3
    end

    subgraph ZKP["2. ZKP / zkVM (RISC Zero / SP1 / Jolt)"]
        Z1["Vendor Prover (Holds Private Witness w: Secret Weights or Bytecode)"]
        Z2["Public Output y + Succinct Proof pi (Verifies y = P(x, w) and Commit(w))"]
        Z3["Untrusted Customer Verifier (Never Sees w; Checks Proof in Milliseconds)"]
        Z1 -->|"Proving Cost: 10^4x to 10^6x"| Z2
        Z2 -->|"Zero Witness Leakage in Transcript"| Z3
    end

    subgraph FHE["3. FHE (TFHE / CKKS)"]
        F1["Data or Weight Owner (Encrypts Input x or Weights w under LWE / RLWE Key)"]
        F2["Untrusted Compute Host (Evaluates Eval(f, Enc(x)) = Enc(f(x)))"]
        F3["Owner Decrypts Result (Host Sees Only Ciphertexts; Pays 10^3x to 10^5x)"]
        F1 -->|"Ciphertext Expansion + Noise Budget"| F2
        F2 -->|"Bootstrapping Refresh"| F3
    end
```

Engineers mix these three models up constantly in design reviews, asking a zero-knowledge proof to hide a server's proprietary code or expecting a CPU enclave to protect a binary shipped to a hostile laptop. Every confusion here buys either a quiet breach or five orders of magnitude of wasted compute.

## Hardware confidential computing: the only boundary near native speed

Move your proprietary weights, routing logic, or trading code off customer laptops onto rented cloud servers or customer-hosted datacenter racks, and hardware Trusted Execution Environments (TEEs) are the only defense boundary that runs near native throughput. The goal is simple: evict the cloud hypervisor, host OS kernel, and datacenter root admin from your Trusted Computing Base (TCB), shrinking trust down to the silicon package, vendor-signed firmware, and your measured guest image.

### CPU TEEs: Intel TDX, AMD SEV-SNP, and Arm CCA

First-generation enclaves like Intel SGX stalled in production because of systems ergonomics, not cryptography. SGX confined process enclaves to a tiny Enclave Page Cache (originally 128 MB), forcing painful app partitioning and severe paging stalls. Modern confidential computing moved isolation up to the VM boundary so unmodified Linux containers and PyTorch servers boot directly inside encrypted domains.

All three major server CPU architectures converged on the same hardware invariant: DRAM encryption alone is useless against a malicious hypervisor without a hardware-checked page-ownership table.

- **Intel TDX (Trust Domain Extensions):** Isolates an entire VM as a Trust Domain (TD).[^4] **MKTME** (Multi-Key Total Memory Encryption) assigns per-TD hardware AES-XTS keys via `PCONFIG` (with SHA-3 cache-line MACs on TME-MK integrity SKUs). **SEAM** (Secure Arbitration Mode), fenced by `SEAMRR` range registers above VMX root mode, runs the Intel-signed **TDX Module**. That module polices Secure EPT mappings and tracks 4 KB frame ownership in the Physical Address Metadata Table (`PAMT`), blocking hypervisor page remapping. Clients verify **DCAP** (Data Center Attestation Primitives) quotes binding initial (`MRTD`) and runtime (`RTMR`) hashes to Intel's fused silicon keys.

- **AMD SEV-SNP (Secure Encrypted Virtualization, Secure Nested Paging):** Base SEV encrypted guest DRAM per ASID and SEV-ES encrypted register save areas (`VMSA`) on `VMEXIT`, yet a hostile hypervisor could still alias two guest physical addresses onto one host frame or replay stale blocks. **SEV-SNP** closes that gap with the **Reverse Map Table (`RMP`)**, a hardware-walked global table indexed by host physical address.[^5] Every 4 KB `RMP` entry binds a frame to one ASID, one guest physical address, and a guest `PVALIDATE` bit; illegal hypervisor remapping faults immediately in silicon.

- **Arm CCA (Confidential Compute Architecture):** TrustZone's two-world split still trusted vendor firmware in Secure world. Arm CCA adds `FEAT_RME`, creating four Physical Address Spaces: Normal, Secure, Root, and **Realm**.[^6] Root EL3 manages the hardware-enforced **Granule Protection Table (`GPT`)**, faulting illegal cross-world touches. Inside Realm-EL2 runs the **Realm Management Monitor (`RMM`)**, mediating the untrusted hypervisor via `RMI` and serving guests via `RSI`.

### GPU confidential computing: Hopper vs. Blackwell TEE-I/O

For AI weights or GPU-accelerated pricing and simulation kernels, a CPU TEE by itself protects nothing. Your 140 GB FP8 checkpoint does not sit in host DRAM. It streams across PCIe into HBM and exchanges activations across NVLink during tensor-parallel collectives. Leave the GPU outside the TEE and host root dumps HBM through the driver or sniffs PCIe DMA rings.

**NVIDIA Hopper (H100 and H200)** introduced the first production GPU TEE.[^7] An on-die security processor establishes a hardware root of trust, attests GPU firmware via SPDM (Security Protocol and Data Model), and locks protected HBM against host reads. But Hopper carried two structural interconnect limits:

1. **Software PCIe bounce buffers:** Hopper lacked native link-layer PCIe encryption bound to host CPU TEEs. Host-to-device copies had to bounce through software-encrypted staging buffers in shared unprotected RAM, burning guest CPU cycles and adding latency on every DMA transfer.
2. **Unencrypted multi-GPU NVLink:** Standard multi-GPU Hopper SXM nodes left direct GPU-to-GPU NVLink traffic unencrypted in hardware. You could isolate a single PCIe H100, or trust the physical chassis enclosure across an 8-GPU node, but multi-GPU tensor parallelism crossed unencrypted copper.

**NVIDIA Blackwell (B200, B300, and GB200)** closes both holes in silicon through **TEE-I/O**.[^8] Over PCIe, Blackwell combines PCI-SIG **TDISP** (TEE Device Interface Security Protocol)[^9] with **PCIe IDE** (Integrity and Data Encryption). TDISP binds and locks a GPU interface straight into a confidential VM, while PCIe IDE runs wire-speed **AES-GCM-256** encryption, authentication, and anti-replay protection directly at the PCIe transaction layer, eliminating software bounce-buffer copies on direct DMA paths. Across multi-GPU nodes and NVLink 5 / NVSwitch fabrics, dedicated on-die crypto engines encrypt and authenticate inter-GPU traffic at line rate with AES-GCM-256.

### Real 2025 and 2026 Blackwell CC numbers (and the software trap)

Many infrastructure teams still avoid GPU Confidential Computing because they heard it costs 30% to 40% of throughput. Empirical 2026 benchmarks on Intel TDX paired with Blackwell B200 and B300 nodes show that number is real, and almost entirely self-inflicted.[^10][^11]

Raw GPU math barely notices CC mode. GPU-local BF16 matrix multiplications run at **0.998x native speed**, with zero loss in usable HBM capacity or power budget.[^10][^11]

The **30% to 40% penalty** hits stock eager-mode serving stacks (such as unpatched vLLM without CUDA graphs), while *The Serialized Bridge* (`arXiv:2606.23969`) documented **13% to 27%** serving drops and inflated KV-cache restore latencies from the same culprit.[^10][^11] Every eager kernel launch or host-to-device synchronization crosses a serialized encrypted VM-to-GPU command channel costing roughly **12 microseconds per host operation**. Fire thousands of un-batched launches per second across that bridge and your GPU starves waiting on host crypto framing.

Capture decode steps inside piecewise CUDA graphs so one host launch dispatches an entire transformer pass, patch async host transfers, and the picture flips:

- **Tuned LLM inference (Intel TDX + Blackwell CC):** **1% to 3% throughput overhead** on large models, including roughly **1.5%** on a 229B Mixture-of-Experts model at TP4 and **3%** at TP8 (`arXiv:2608.26575`).[^10] NVIDIA's tuned SGLang and FlashInfer runs land up to 98% of unsecured throughput.[^8]
- **Multi-GPU training (8-GPU TP/EP):** **10% to 13% overhead**, set by the irreducible hardware cost of encrypting continuous gradient AllReduce and AllToAll collectives over NVLink.[^10]

Paying 1.5% to 3% to lock proprietary weights and routing logic out of a cloud hypervisor's reach is an easy trade. Any commercial inference API running high-margin models on rented GPUs has little excuse left not to benchmark TDX plus Blackwell TEE-I/O.

### Where hardware TEEs fail

Low overhead makes teams overconfident. Remote attestation proves exactly one narrow fact: *a measured software hash booted inside genuine vendor silicon whose fused signing key has not been revoked*. It never makes hardware leakage impossible.

Four failure classes break TEE assumptions in practice:

1. **Microarchitectural and compiler-reintroduced side channels:** Guest VMs share L1/L2/LLC caches, TLBs, branch predictors, and execution units with the host. A hostile hypervisor controls page tables and scheduling; by unmapping guest pages and tracking fault sequences (controlled-channel attacks), it reconstructs control flow at 4 KB page granularity without reading plaintext memory. Worse, optimizing compilers silently turn branchless constant-time C bitmasks back into secret-dependent conditional branches (`je` or `beqz`), as we walked through in [A Language Spec Has No Threat Model]({% post_url 2026-12-02-a-language-spec-has-no-threat-model %}).
2. **Speculative execution and software fault injection:** Pure host software has cracked silicon isolation repeatedly. **Foreshadow** (`CVE-2018-3615`, L1 Terminal Fault) leaked Intel SGX enclave memory and fused attestation keys directly out of L1 data cache via transient loads.[^12] **Plundervolt** (`CVE-2019-11157`) abused privileged dynamic voltage scaling to undervolt Intel cores mid-enclave, inducing deterministic bit-flips inside registers before data reached encrypted DRAM.[^13] **Inception** (`CVE-2023-20569`) poisoned AMD Zen 1 through Zen 4 return stack buffers through transient training to leak arbitrary privileged memory.[^14] Even AMD SEV-SNP's hardware integrity fell to **CacheWarp** (`CVE-2023-20592`): a malicious hypervisor executed legacy x86 `INVD` to drop dirty guest cache lines without writeback, rolling VM state backward to bypass authentication checks and extract keys.[^15]
3. **Physical DRAM interposers:** Cloud TEEs assume nobody holds physical probes over your DIMM slots. Break that assumption and the boundary crumbles. **BadRAM** tampered with DDR4/DDR5 Serial Presence Detect (SPD) metadata to force physical memory aliasing on AMD SEV-SNP.[^16] **Battering RAM** and **TEE.fail** pushed further, attaching low-cost physical interposers to DDR4 and DDR5 memory buses to exploit deterministic AES-XTS encryption (without full-DRAM Merkle integrity trees) and extract attestation keys from real Intel TDX and AMD SEV-SNP servers.[^17][^18]
4. **Centralized vendor trust:** Your chain of trust terminates at Intel, AMD, Arm, or NVIDIA signing keys and attestation services (Intel PCS, AMD KDS, NVIDIA NRAS). One compromised platform key on a physically owned server lets an attacker sign forged quotes until that TCB level is revoked.

Hardware TEEs belong in physically audited datacenters as strong defense-in-depth against cloud hypervisor compromise, multi-tenant neighbors, and insider ops access at ~2% latency cost. They will **not** protect a proprietary binary shipped onto a customer's physical desktop or edge box.

## Zero-knowledge proofs and zkVMs: stop confusing integrity with secrecy

I hate hearing architects say, "Let's put our proprietary algorithm inside a zero-knowledge proof so nobody can reverse engineer it." That sentence tangles three orthogonal cryptographic properties, and chasing it wastes months.

Fix the math first. Let $$P$$ be a program (or circuit), $$x$$ the public input, $$w$$ the private witness, and $$y = P(x, w)$$ the public output. Zero-knowledge proof systems separate three distinct properties:

1. **Execution integrity (soundness and succinctness):** A compact proof $$\pi$$ convinces a verifier that $$y = P(x, w)$$ ran faithfully without forcing the verifier to re-execute $$P$$.
2. **Zero-knowledge (witness privacy):** The proof $$\pi$$ leaks zero information about the **private witness** $$w$$ beyond the truth of $$y = P(x, w)$$.
3. **Program confidentiality (code privacy):** Hiding $$P$$ itself from the verifier.

Standard SNARKs, STARKs, and RISC-V zkVMs give you (1) and (2). **They do not give you (3).** The verifier must hold a verification key (or ELF program digest) derived directly from $$P$$; otherwise the verifier has no idea which computation $$\pi$$ actually proved. Hand a customer an unaudited mystery image hash and you might as well prove `return 42`.

Protecting proprietary IP with ZKPs works by keeping execution on your own server and moving the secret out of $$P$$ into the **private witness $$w$$**:

- **Committed weights as witness $$w$$:** Publish a generic evaluator $$P$$ (a fixed transformer architecture or pricing template) and bind your secret weights once to a public commitment $$C = \text{Commit}(w, r)$$. Run inference server-side and return $$y$$ plus a succinct proof $$\pi$$ certifying $$C = \text{Commit}(w, r)$$ and $$y = P(x, w)$$. Customers never touch your weights or binary, yet verify you did not silently swap in a cheaper quantized model.
- **Proprietary bytecode as witness $$w$$:** Make public $$P$$ a universal VM interpreter and commit your bytecode inside $$w$$, keeping business rules server-side while proving consistent policy enforcement across customers.

Zero-knowledge guarantees only that the **proof transcript $$\pi$$** leaks nothing about $$w$$. It never stops black-box model extraction from repeated public query pairs $$(x_i, y_i)$$. Answer 10 linearly independent queries against a secret 10-parameter linear model and an adversary solves for your weights by Gaussian elimination without inspecting a single proof byte.

### Why arithmetic circuits punish ordinary systems code

Proof systems do not check x86 instructions or IEEE-754 floats. They enforce polynomial identities over a prime finite field $$\mathbb{F}_p$$, ranging from 254-bit pairing fields like BN254 down to 31-bit and 64-bit STARK fields like BabyBear ($$p = 2^{31} - 2^{27} + 1$$) and Goldilocks ($$p = 2^{64} - 2^{32} + 1$$).

Two arithmetization frontends dominate:

- **R1CS (Rank-1 Constraint System):** Native to **Groth16**.[^19] Execution flattens into a witness vector $$z \in \mathbb{F}_p^m$$ satisfying sparse quadratic equations:

$$(A \cdot z) \circ (B \cdot z) = (C \cdot z) \pmod{p}$$

where $$\circ$$ is elementwise multiplication. Additions and constant scalings fold free into the sparse matrices $$A, B, C$$; every non-linear multiplication costs one row.

- **PLONKish and AIR (Algebraic Intermediate Representation):** Used by **PLONK**,[^20] Halo2, and **Plonky3**.[^21] Execution populates a rectangular trace table of width $$W$$ and power-of-two height $$T$$ governed by low-degree row-transition polynomials, permutation copy constraints, and lookup tables.

This cost model inverts CPU intuition. On x86, `XOR` and bit shifts take a single cycle and SHA-256 flies on dedicated silicon extensions. Inside an R1CS or AIR circuit over $$\mathbb{F}_p$$, bitwise ops have no native primitive. You must split every 32-bit word into 32 Boolean field wires $$b_i \in \{0, 1\}$$ (each burning a quadratic constraint $$b_i(1 - b_i) = 0$$) and emulate rotations and XORs arithmetically. One SHA-256 compression eats roughly 20,000 to 30,000 constraints. Switch to an arithmetization-friendly hash like **Poseidon2**,[^22] whose S-box is simply $$x \mapsto x^d \pmod{p}$$ in native field math, and a permutation shrinks to a few hundred constraints.

### Proof systems, RISC-V zkVMs, and why LLVM breaks them

Hand-writing R1CS circuits for business logic is slow and dangerous; one under-constrained wire lets a prover forge fake results. Production teams increasingly compile standard Rust or C++ via LLVM into RV32IM/RV64IM ELF binaries and prove the CPU trace inside general-purpose **RISC-V zkVMs**:

- **Groth16**[^19] delivers tiny ~200-byte pairing proofs and millisecond verification, at the cost of a circuit-specific trusted setup. STARK zkVMs routinely wrap their final proof inside Groth16 just to shrink a 500 KB STARK down to 200 bytes.
- **PLONK and Halo2**[^20] replace per-circuit setups with universal or transparent commitments while adding custom gates and lookup arguments.
- **STARKs, Plonky3, RISC Zero, and SP1:** **RISC Zero**[^23] and Succinct's **SP1**[^24] (powered by **Plonky3**[^21]) prove RISC-V traces via FRI-based STARKs over small fields, attaching dedicated precompile circuits for Keccak, SHA-256, and elliptic curves so crypto never crawls through generic CPU emulation.
- **Jolt and Lasso:** Instead of hand-writing monolithic AIR polynomials for every RISC-V opcode, **Jolt**[^25] reduces instruction decoding and ALU transitions to large decomposable lookup tables verified via **Lasso**[^26] and sumcheck over multilinear extensions.

Then compiler assumptions collided with zkVMs. Because RISC Zero and SP1 consume LLVM-compiled RISC-V binaries, teams flipped on `-O3` expecting shorter traces. As I argued in [Nothing in the Compiler Stack Is Disappearing]({% post_url 2026-12-22-nothing-in-the-compiler-stack-is-disappearing %}), every compiler pass bakes in a cost model of the target machine.

Gassmann, Chaliasos, Sotiropoulos, and Su evaluated standard LLVM passes on RISC Zero and SP1 (`arXiv:2508.17518`) and exposed a brutal inversion.[^27] **Loop-Invariant Code Motion (`LICM`)**, nearly always a win on x86 and Arm, actively hurts zkVMs. Enabling `LICM` increased memory paging cycles by **32% on average** and caused proving slowdowns up to **2.7x on RISC Zero** and **1.7x on SP1** (on benchmarks like `npb-lu`).[^27] On a physical CPU, hoisting address calculations and threading live values through loop-closed SSA (LCSSA) exit phi nodes hides behind L1 cache. Inside a zkVM, memory is not free SRAM; every touched page must be cryptographically authenticated across execution segments (~1,130 cycles per paging event in RISC Zero). Extra `getelementptr` instructions and stretched lifetimes blow up paging cycles faster than saved ALU ops can pay back.

Even with tuned compiler flags, precompiles, and GPU-accelerated NTTs and Multi-Scalar Multiplications (MSMs), **zkVM proving runs $$10^4\times$$ to $$10^6\times$$ slower than native CPU execution**. Use ZKPs to prove compact, high-leverage invariants (settlement math, billing ledgers, compliance checks, or attested model commitments), never raw video encoding or per-token 70B LLM decode.

### Runnable verification: R1CS witness checks and Fiat-Shamir zero-knowledge

Run this self-contained Python script (stdlib only) to see concretely what a ZKP proves versus what it hides over a verified 256-bit safe prime $$p = 2q + 1 = 2^{256} - 36113$$. A vendor holds secret weights $$w = (w_0, w_1, w_2)$$ evaluating $$y = w_0 x^2 + w_1 x + w_2 \pmod{q}$$, encoded as three R1CS rows and bound once to a Pedersen commitment $$C = g_0^{w_0} g_1^{w_1} g_2^{w_2} h^r \pmod{p}$$. A strong Fiat-Shamir Sigma protocol proves simultaneously that the committed weights open $$C$$ and evaluate to $$y$$ at $$x$$.

```python
import hashlib
import secrets

# 1. Verified 256-bit safe prime p = 2q + 1 (didactic demo; use an elliptic
#    curve group like Ristretto255 or BLS12-381 for 128-bit production security).
P = (1 << 256) - 36113
Q = (P - 1) // 2

def hash_to_gen(label: str) -> int:
    # 2. Nothing-up-my-sleeve generators in subgroup G of prime order Q.
    #    Squaring mod P lands in quadratic residues so dlog(g_i, g_j) is unknown.
    h = int.from_bytes(hashlib.sha256(label.encode()).digest(), "big") % P
    g = pow(h, 2, P)
    assert g not in (0, 1, P - 1) and pow(g, Q, P) == 1
    return g

G0, G1, G2, H = (hash_to_gen(f"model_commit_gen_{i}") for i in range(4))

def check_r1cs(x: int, y: int, w: tuple[int, int, int]) -> bool:
    # 3. R1CS circuit for y = w0*x^2 + w1*x + w2 (mod Q).
    #    Witness z = [1, x, y, w0, w1, w2, t1, t2] with t1=x^2, t2=w0*t1.
    w0, w1, w2 = w
    t1, t2 = (x * x) % Q, (w0 * x * x) % Q
    z = [1, x, y, w0, w1, w2, t1, t2]
    rows = [
        ({1: 1}, {1: 1}, {6: 1}),               # x * x = t1
        ({3: 1}, {6: 1}, {7: 1}),               # w0 * t1 = t2
        ({4: 1}, {1: 1}, {2: 1, 7: -1, 5: -1}), # w1 * x = y - t2 - w2
    ]
    dot = lambda vec: sum(c * z[i] for i, c in vec.items()) % Q
    return all((dot(A) * dot(B) - dot(C)) % Q == 0 for A, B, C in rows)

def commit_weights(w: tuple[int, int, int], r: int) -> int:
    # 4. Pedersen commitment binds secret weights without revealing them.
    return (pow(G0, w[0], P) * pow(G1, w[1], P) * pow(G2, w[2], P) * pow(H, r, P)) % P

def fiat_shamir(C: int, x: int, y: int, T_c: int, T_y: int) -> int:
    # 5. Strong Fiat-Shamir binds public statement (C, x, y) AND (T_c, T_y).
    data = "|".join(map(str, (C, x, y, T_c, T_y))).encode()
    return int.from_bytes(hashlib.sha256(data).digest(), "big") % Q

def prove_inference(C: int, x: int, y: int, w: tuple[int, int, int], r: int):
    # 6. Prove knowledge of (w, r) opening C and evaluating to y at x.
    assert check_r1cs(x, y, w), "witness violates R1CS constraints"
    a0, a1, a2, ar = (secrets.randbelow(Q) for _ in range(4))
    T_c = commit_weights((a0, a1, a2), ar)
    T_y = (a0 * x * x + a1 * x + a2) % Q
    e = fiat_shamir(C, x, y, T_c, T_y)
    s = tuple((ai + e * wi) % Q for ai, wi in zip((a0, a1, a2, ar), (*w, r)))
    return (T_c, T_y, s)

def verify_inference(C: int, x: int, y: int, proof, override_e=None) -> bool:
    T_c, T_y, (s0, s1, s2, sr) = proof
    e = fiat_shamir(C, x, y, T_c, T_y) if override_e is None else override_e
    # 7. Check Pedersen opening and linear evaluation relation simultaneously.
    ok_c = commit_weights((s0, s1, s2), sr) == (T_c * pow(C, e, P)) % P
    ok_y = (s0 * x * x + s1 * x + s2) % Q == (T_y + e * y) % Q
    return ok_c and ok_y

def simulate_transcript(C: int, x: int, y: int):
    # 8. Zero-knowledge simulator: touches ZERO secret weights (only public C, x, y).
    e = secrets.randbelow(Q)
    s0, s1, s2, sr = (secrets.randbelow(Q) for _ in range(4))
    T_c = (commit_weights((s0, s1, s2), sr) * pow(C, Q - e, P)) % P
    T_y = (s0 * x * x + s1 * x + s2 - e * y) % Q
    return e, (T_c, T_y, (s0, s1, s2, sr))

# --- Completeness, soundness, binding, and ZK verification ---
secret_w = (314159, 265358, 979323)
blind_r = secrets.randbelow(Q)
C_model = commit_weights(secret_w, blind_r)
x_pub = 42
y_pub = (secret_w[0] * x_pub**2 + secret_w[1] * x_pub + secret_w[2]) % Q

proof = prove_inference(C_model, x_pub, y_pub, secret_w, blind_r)
assert verify_inference(C_model, x_pub, y_pub, proof)                          # Completeness
assert not check_r1cs(x_pub, (y_pub + 1) % Q, secret_w)                        # R1CS rejects tamper
assert not verify_inference(C_model, x_pub, (y_pub + 1) % Q, proof)            # ZKP rejects tamper

fake_w = (1, 1, (y_pub - x_pub**2 - x_pub) % Q)                                # Hits y_pub, wrong C
assert check_r1cs(x_pub, y_pub, fake_w)
assert not verify_inference(C_model, x_pub, y_pub, prove_inference(C_model, x_pub, y_pub, fake_w, blind_r))

sim_e, sim_proof = simulate_transcript(C_model, x_pub, y_pub)
assert verify_inference(C_model, x_pub, y_pub, sim_proof, override_e=sim_e)    # Honest-Verifier ZK
print("ALL CHECKS PASSED")
```

Look closely at the last two checks. `fake_w` satisfies `check_r1cs(x_pub, y_pub, fake_w)` cleanly because it evaluates to `y_pub`, yet `verify_inference` rejects its proof because `fake_w` cannot open `C_model` without breaking discrete logarithms across the nothing-up-my-sleeve generators. Meanwhile, `simulate_transcript` never reads `secret_w` or `blind_r`, yet samples a transcript with the exact same probability distribution as a real proof, demonstrating zero witness leakage. Still, serve three honest queries at $$x = 41, 42, 43$$ and an adversary recovers `secret_w` by Lagrange interpolation over the three public outputs without touching the proof. Cryptography protects the witness inside the transcript; rate limits and output quantization guard against model extraction.

## FHE, MPC, and iO: computing when the host is completely untrusted

TEEs trust silicon vendors and datacenter physical security. ZKPs assume the prover runs on a server that already sees the secret witness in cleartext. When your threat model rejects both, three cryptographic tools let you compute without trusting any single host's hardware.

### Fully Homomorphic Encryption (FHE)

Fully Homomorphic Encryption evaluates a function $$f$$ directly over ciphertexts without possessing the secret key:

$$\text{Dec}\big(sk, \ \text{Eval}(f, \text{Enc}(pk, x))\big) = f(x)$$

Built on Craig Gentry's 2009 bootstrapping breakthrough[^28] and lattice hardness assumptions (**Learning With Errors (LWE)** and **Ring-LWE (RLWE)**), every fresh ciphertext masks its plaintext behind random noise $$e$$. Additions grow noise linearly; homomorphic multiplications multiply noise terms together, squaring noise magnitude across multiplicative layers. Let noise cross the decryption threshold and the message corrupts irreparably.

Fixed-depth circuits without noise refresh run under **leveled HE**. Arbitrary-depth computation requires **bootstrapping**: homomorphically evaluating the scheme's own decryption circuit using an encrypted copy of the secret key to reset the ciphertext's noise budget. That single operation produces FHE's **$$10^3\times$$ to $$10^5\times$$** compute and memory wall.

Two production families divide the workload space:

- **TFHE (Fast FHE over the Torus / CGGI):**[^29] Implemented in Zama's `TFHE-rs`[^30] and OpenFHE.[^31] TFHE encrypts small integers or bits over the torus $$\mathbb{T} = \mathbb{R} / \mathbb{Z}$$ and relies on **Programmable Bootstrapping (PBS)**: each bootstrap refreshes noise *and* evaluates an arbitrary lookup table (a Boolean gate, integer comparison, or ReLU) in one step, taking milliseconds per gate on CPU and accelerating on GPUs and FPGAs. Strong on exact comparisons and decision trees; weak on large dense GEMMs.
- **CKKS (Cheon-Kim-Kim-Song):**[^32] Implemented in OpenFHE[^31] and Microsoft SEAL. CKKS treats noise as fixed-point rounding error and packs thousands of real or complex slots into one RLWE polynomial for SIMD vector math. Linear layers and convolutions vectorize naturally across slots, while non-linearities require high-degree Chebyshev polynomial approximations and CKKS bootstrapping burns heavy homomorphic DFT steps (`CoeffsToSlots` and `SlotsToCoeffs`).

You can invert standard FHE to hide **proprietary weights or circuit control bits** instead of user inputs: encrypt your weights under your own key and let an untrusted server run inference against plaintext inputs. Two hard limits remain. Ciphertext expansion turns 4-byte floats into kilobytes of ring elements, saturating memory bandwidth. And the key owner still has to decrypt the final output (or split decryption via threshold FHE), so you still cannot hand an offline standalone binary plus decryption key to an untrusted laptop. Production FHE fits narrow, latency-tolerant tasks: encrypted private lookups, watchlist matching, small tabular scoring, and regulated cross-org analytics.

### Multi-Party Computation (MPC: Secret Sharing and Garbled Circuits)

**Multi-Party Computation** splits secrets across $$N$$ non-colluding parties so no single host ever reconstructs plaintext weights or inputs. **Additive or Shamir secret sharing** (SPDZ, ABY) splits a weight $$w \in \mathbb{F}_p$$ into random shares $$w_1 + w_2 \equiv w \pmod{p}$$: linear operations execute locally with zero traffic, while secret-by-secret multiplications consume precomputed Beaver triples across an interactive round trip. **Yao's Garbled Circuits** evaluate non-linear Boolean comparisons in constant rounds between two parties using encrypted truth tables and oblivious transfer.

MPC is **network-bound**, not ALU-bound. Over a 100 Gbps datacenter LAN with sub-millisecond RTT, 2PC/3PC private inference crushes FHE by orders of magnitude. Spread those nodes across independent clouds over a 30 ms WAN link and deep non-linear layers choke on sequential RTT rounds and gigabytes of correlated randomness. Worse, non-collusion is an organizational guarantee disguised as cryptography: run both parties inside two accounts controlled by one ops team and your security margin drops to zero.

### Indistinguishability Obfuscation ($$i\mathcal{O}$$)

Every software vendor really wants cryptographic program obfuscation: compile proprietary code $$P$$ into an obfuscated binary $$\tilde{P}$$ that runs natively on untrusted hardware while leaking no more than black-box queries. Because ideal "virtual black-box" obfuscation is mathematically impossible for general programs, cryptographers formalized **Indistinguishability Obfuscation ($$i\mathcal{O}$$)**, ensuring that for any two equal-size functionally equivalent circuits $$C_1$$ and $$C_2$$, $$i\mathcal{O}(C_1)$$ and $$i\mathcal{O}(C_2)$$ are computationally indistinguishable.

At STOC 2021, **Jain, Lin, and Sahai** proved general-circuit $$i\mathcal{O}$$ exists from four standard assumptions: sub-exponential LWE, LPN over large fields, PRGs in $$\mathsf{NC}^0$$, and SXDH on bilinear groups.[^33] That closed the theoretical feasibility problem after years of broken multilinear-map candidates.

In shipping software, nothing moved. Concrete $$i\mathcal{O}$$ constructions carry runtime and size blowups well above **$$10^{10}\times$$**, keeping cryptographic obfuscation strictly on chalkboards for the foreseeable future.

## Picking the right boundary before you ship a single line

Put every defense mechanism on one engineering yardstick before committing a team to a multi-quarter build:

| Mechanism | Trust Assumption | What Stays Secret | Typical Overhead vs. Native | Dominant Bottleneck | Viable Post-AI Production Use Case |
| --- | --- | --- | --- | --- | --- |
| **Native CPU / GPU** | Full trust in host OS, hypervisor, and physical operator | Nothing against host admin or binary holder | **1x** (baseline) | HBM bandwidth, compute, network | Open-weight serving, internal trusted clusters |
| **CPU + GPU TEE** (TDX / SEV-SNP + Blackwell TEE-I/O) | Silicon vendor (Intel/AMD/Arm/NVIDIA), signed firmware, physical datacenter perimeter | Code, weights, and user inputs from cloud hypervisor and host OS | **1.01x to 1.03x** (tuned LLM inference); **1.10x to 1.13x** (8-GPU training); **1.3x to 1.4x** (stock eager stack) | Serialized host-GPU command bridge (~12 us/op), encrypted NVLink collectives | Proprietary LLM APIs, cloud SaaS IP on rented GPUs, confidential multi-tenant inference |
| **ZKP / zkVM** (RISC Zero / SP1 / Jolt) | Cryptographic hardness (hash / pairing / discrete log); prover runs on trusted host | Private witness $$w$$ (committed weights or secret inputs) from verifier; **not** public program $$P$$ | **$$10^4\times$$ to $$10^6\times$$** proving cost; **ms** verification | Trace length, zkVM memory paging, MSM / NTT arithmetic | Verifiable billing and settlement, attested model-commitment checks, compliance proofs |
| **FHE** (TFHE / CKKS) | Lattice hardness (LWE / RLWE); zero trust in compute host | Encrypted inputs (or encrypted weights/circuits) from untrusted host | **$$10^3\times$$ to $$10^5\times$$** | Noise-budget bootstrapping, ciphertext expansion (KB to MB per vector) | Encrypted private lookups, narrow tabular risk/fraud scoring, regulated analytics |
| **2PC / MPC** (Secret Sharing / Garbled Circuits) | Non-collusion across $$N$$ independent compute operators | Split weights and inputs unless collusion threshold breaks | **$$10^1\times$$ to $$10^3\times$$** (LAN); worse over WAN | Interactive network RTT rounds and correlated-randomness bandwidth | Cross-organization private joins, threshold key custody, LAN-colocated private ML |
| **Cryptographic $$i\mathcal{O}$$** (Jain-Lin-Sahai) | Standard lattice, LPN, PRG, and bilinear assumptions | Implementation details of arbitrary distributed circuit $$P$$ | **$$>10^{10}\times$$** (impractical) | Polynomial circuit blowup and heavy functional encryption layers | Theoretical baseline only; not shippable software |

Four engineering rules govern production deployments:

1. **Pull proprietary IP behind an attested API whenever your product allows it.** Stop shipping stripped binaries when an API works. Run your engine inside an Intel TDX or AMD SEV-SNP confidential VM attached to Blackwell TEE-I/O GPUs, gate KMS decryption keys on verified DCAP and SPDM quotes, and fix CUDA graph capture so you pay 2% instead of 35%.
2. **Compose TEEs with ZKPs instead of forcing one primitive to replace the other.** Execute heavy workloads at near-native speed inside an attested TEE, then emit a compact ZKP over the narrow billing, compliance, or model-commitment checkpoint when customers refuse to trust hardware vendors alone.
3. **Quarantine FHE and MPC to tiny, high-margin kernels.** If contracts forbid trusting silicon vendors or single cloud operators, isolate the minimal sensitive predicate (a watchlist lookup, a threshold signature, a 20-feature tabular scorer) and run only that kernel under TFHE, CKKS, or 2PC.
4. **Confront the one boundary none of these solve: untrusted client silicon.** If you ship a desktop CAD geometry kernel, an offline automotive perception stack, a game anti-cheat module, or an embedded DSP codec where offline execution and microsecond latency force native binaries onto customer hardware, physical interposers break client TEEs, ZKPs require keeping witnesses off the device, FHE cannot ship keys alongside ciphertexts, and cryptographic $$i\mathcal{O}$$ is $$10^{10}\times$$ too slow.

When native code must execute on silicon your adversary owns, the compiler is your last line of defense. In Part 2, [Compiler Obfuscation Against AI Reverse Engineering]({% post_url 2026-12-31-compiler-obfuscation-against-ai-reverse-engineering %}), we drop into LLVM IR, machine code, and agentic decompiler benchmarks to separate obfuscation passes that survive LLM reverse engineering from classics that fold in seconds.

---

## References

[^1]: **LaurieWired, *"GhidraMCP: Model Context Protocol Server for Ghidra"* (2025):** Open-source MCP server bridging Ghidra's decompiler and binary analysis APIs directly to LLM agents for automated function renaming, struct inference, and binary exploration. ([GitHub](https://github.com/LaurieWired/GhidraMCP))

[^2]: **Hanzhuo Tan, Qi Luo, Jing Li, and Yuqun Zhang, *"LLM4Decompile: Decompiling Binary Code with Large Language Models,"* EMNLP 2024 (arXiv:2403.05286):** Evaluates open-source decompilation LLMs trained to lift stripped x86 assembly and Ghidra pseudo-C back into compilable, re-executable C source code. ([arXiv](https://arxiv.org/abs/2403.05286))

[^3]: **ReCopilot Authors, *"ReCopilot: Reverse Engineering Copilot in Binary Analysis,"* arXiv:2505.16366 (May 2025):** Benchmarks LLM-assisted binary reverse engineering across stripped binaries including symbol recovery, type reconstruction, and semantic code summarization. ([arXiv](https://arxiv.org/abs/2505.16366))

[^4]: **Intel Corporation, *"Intel Trust Domain Extensions (Intel TDX) Architecture Specification and Technical Overview":*** Details Trust Domain VM isolation, MKTME per-TD AES-XTS memory encryption, Secure Arbitration Mode (SEAM), Secure EPT, PAMT, and DCAP remote attestation (`MRTD` and `RTMR` quote verification). ([Intel Developer](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-trust-domain-extensions.html))

[^5]: **AMD, *"AMD SEV-SNP: Strengthening VM Isolation with Integrity Protection and More"* (Whitepaper):** Specifies Secure Nested Paging and the hardware-checked Reverse Map Table (`RMP`) preventing malicious hypervisor page remapping, aliasing, and ciphertext replay attacks. ([AMD Whitepaper PDF](https://www.amd.com/content/dam/amd/en/documents/epyc-business-docs/white-papers/SEV-SNP-strengthening-vm-isolation-with-integrity-protection-and-more.pdf))

[^6]: **Arm Limited, *"Arm Confidential Compute Architecture (Arm CCA)":*** Introduces the four-world Realm Management Extension (`FEAT_RME`), EL3-managed Granule Protection Table (`GPT`), and the Realm Management Monitor (`RMM`) with `RMI` and `RSI` interfaces. ([Arm Developer](https://developer.arm.com/Processors/Arm%20Confidential%20Compute%20Architecture))

[^7]: **NVIDIA, *"Confidential Computing on NVIDIA H100 GPUs for Secure and Trustworthy AI":*** Details Hopper's on-die hardware root of trust, SPDM device attestation, HBM isolation, and software-encrypted PCIe bounce-buffer staging with CPU TEEs. ([NVIDIA Technical Blog](https://developer.nvidia.com/blog/confidential-computing-on-h100-gpus-for-secure-and-trustworthy-ai/))

[^8]: **NVIDIA, *"Hardware-Rooted AI Security That Won't Slow You Down"* (July 2026):** Documents Blackwell TEE-I/O, NRAS attestation, and framework optimizations (FlashInfer, SGLang, piecewise CUDA graphs) achieving up to 98% of unsecured inference throughput on HGX B200 and B300 systems. ([NVIDIA Technical Blog](https://developer.nvidia.com/blog/hardware-rooted-ai-security-that-wont-slow-you-down/))

[^9]: **PCI-SIG, *"PCI Express Base Specifications: TEE Device Interface Security Protocol (TDISP) and Integrity and Data Encryption (IDE)":*** Industry-standard PCIe protocols enabling confidential VMs to attach PCIe accelerators securely with wire-speed AES-GCM-256 link encryption and replay protection. ([PCI-SIG Specifications](https://pcisig.com/specifications))

[^10]: **Amean Asad and Ansgar Grunseid, *"Benchmarking Confidential Computing Performance on NVIDIA Blackwell GPUs,"* arXiv:2608.26575 (2026):** Measures Intel TDX plus NVIDIA Blackwell B200 CC across LLM inference and training, documenting 1% to 3% tuned inference overhead (~1.5% on a 229B MoE at TP4, ~3% at TP8), 30% to 40% stock eager-mode penalties, and 10% to 13% 8-GPU distributed training overhead. ([arXiv](https://arxiv.org/abs/2608.26575))

[^11]: **Hang Yin and Kevin Wang, *"The Serialized Bridge: Understanding and Recovering LLM Serving Performance under Blackwell GPU Confidential Computing,"* arXiv:2606.23969 (2026):** Demonstrates near-native (~0.998x) GPU-local BF16 matmul under Blackwell CC while attributing 13% to 27% serving throughput losses and KV-cache restore spikes to the serialized encrypted VM-to-GPU bridge. ([arXiv](https://arxiv.org/abs/2606.23969))

[^12]: **Jo Van Bulck et al., *"Foreshadow: Extracting the Keys to the Intel SGX Kingdom with Transient Out-of-Order Execution,"* USENIX Security 2018 (CVE-2018-3615):** Demonstrates L1 Terminal Fault speculative leakage extracting Intel SGX enclave memory and fused attestation keys directly from L1 data cache. ([Foreshadow Project](https://foreshadowattack.eu/))

[^13]: **Kit Murdock, David Oswald, Flavio D. Garcia, Jo Van Bulck, Frank Piessens, and Daniel Gruss, *"Plundervolt: Software-based Fault Injection Attacks against Intel SGX,"* IEEE S&P 2020 (CVE-2019-11157):** Shows privileged software abusing CPU dynamic voltage scaling interfaces to induce deterministic register bit-flips inside SGX enclaves. ([Plundervolt Project](https://plundervolt.com/))

[^14]: **Daniël Trujillo, Johannes Wikner, and Kaveh Razavi, *"Inception: Exposing New Attack Surfaces with Training in Transient Execution,"* USENIX Security 2023 (CVE-2023-20569):** Introduces Training in Transient Execution poisoning AMD Zen 1 through Zen 4 return stack buffers to leak arbitrary privileged memory. ([ETH Zurich COMSEC](https://comsec.ethz.ch/research/microarch/inception/))

[^15]: **Ruiyi Zhang, Lukas Gerlach, Daniel Weber, Lorenz Hetterich, Youheng Lü, Andreas Kogler, and Michael Schwarz, *"CacheWarp: Software-based Fault Injection using Selective State Reset,"* USENIX Security 2024 (CVE-2023-20592):** Abuses the x86 `INVD` instruction from a malicious hypervisor to discard modified cache lines inside AMD SEV-ES and SEV-SNP guests, breaking memory integrity via state rollback. ([USENIX Security 2024](https://www.usenix.org/conference/usenixsecurity24/presentation/zhang-ruiyi))

[^16]: **Jesse De Meulemeester, Luca Wilke, David Oswald, Thomas Eisenbarth, Ingrid Verbauwhede, and Jo Van Bulck, *"BadRAM: Practical Memory Aliasing Attacks on Trusted Execution Environments,"* IEEE S&P:** Exploits tampered DDR4/DDR5 SPD metadata to break AMD SEV-SNP memory integrity via physical address aliasing. ([BadRAM Project](https://badram.eu/))

[^17]: **Jesse De Meulemeester, David Oswald, Ingrid Verbauwhede, and Jo Van Bulck, *"Battering RAM: Low-Cost Interposer Attacks on Confidential Computing via Dynamic Memory Aliasing,"* IEEE S&P:** Demonstrates low-cost physical memory bus interposers breaking hardware TEE guarantees through dynamic aliasing. ([Battering RAM Project](https://batteringram.eu/))

[^18]: **Jalen Chuang, Alex Seto, Nicolás Berrios, Stephan van Schaik, Christina Garman, and Daniel Genkin, *"TEE.fail: Breaking Trusted Execution Environments via DDR5 Memory Bus Interposition,"* IEEE S&P:** Uses low-cost DDR5 physical bus interposition against deterministic memory encryption to extract attestation keys from server TEEs. ([TEE.fail Project](https://tee.fail/))

[^19]: **Jens Groth, *"On the Size of Pairing-based Non-interactive Arguments,"* EUROCRYPT 2016 (IACR ePrint 2016/260):** Introduces the Groth16 zk-SNARK achieving constant-size ~200-byte proofs and fast pairing verification for R1CS arithmetic circuits. ([IACR ePrint](https://eprint.iacr.org/2016/260))

[^20]: **Ariel Gabizon, Zac Williamson, and Oana Ciobotaru, *"PLONK: Permutations over Lagrange-bases for Oecumenical Noninteractive arguments of Knowledge,"* IACR ePrint 2019/953:** Introduces universal-SRS SNARKs over arithmetized execution traces with permutation copy constraints, later extended by Halo2 and custom lookup gates. ([IACR ePrint](https://eprint.iacr.org/2019/953))

[^21]: **Polygon Zero, *"Plonky3: A Toolkit for Implementing Polynomial IOPs (PIOPs)":*** Modular Rust toolkit providing small-field STARK primitives (BabyBear, Goldilocks, FRI) powering modern zkVMs. ([GitHub](https://github.com/Plonky3/Plonky3))

[^22]: **Lorenzo Grassi, Dmitry Khovratovich, and Markus Schofnegger, *"Poseidon2: A Faster Version of the Poseidon Hash Function,"* AFRICACRYPT 2023 (IACR ePrint 2023/323):** Algebraic hash permutation optimized for native finite-field arithmetic inside SNARK and STARK circuits, drastically reducing constraint counts compared to SHA-256. ([IACR ePrint](https://eprint.iacr.org/2023/323))

[^23]: **RISC Zero, *"RISC Zero zkVM":*** General-purpose STARK-based RISC-V zero-knowledge virtual machine compiling standard Rust and C++ ELF binaries into verifiable execution traces. ([GitHub](https://github.com/risc0/risc0))

[^24]: **Succinct Labs, *"SP1: Performant, Open-Source Zero-Knowledge Virtual Machine":*** High-throughput RISC-V zkVM built on Plonky3 with hardware-style cryptographic precompile circuits. ([GitHub](https://github.com/succinctlabs/sp1))

[^25]: **Arasu Arun, Srinath Setty, and Justin Thaler, *"Jolt: SNARKs for Virtual Machines via Lookups,"* EUROCRYPT 2024 (IACR ePrint 2023/1217):** Proves RISC-V VM execution via lookup arguments and sumcheck over multilinear extensions rather than monolithic hand-written AIR constraints. ([IACR ePrint](https://eprint.iacr.org/2023/1217))

[^26]: **Srinath Setty, Justin Thaler, and Riad Wahby, *"Unlocking the Lookup Singularity with Lasso,"* EUROCRYPT 2024 (IACR ePrint 2023/1216):** Introduces sparse lookup arguments over decomposable structured tables that power Jolt's instruction-execution proofs. ([IACR ePrint](https://eprint.iacr.org/2023/1216))

[^27]: **Thomas Gassmann, Stefanos Chaliasos, Thodoris Sotiropoulos, and Zhendong Su, *"Evaluating Compiler Optimization Impacts on zkVM Performance,"* ASPLOS (arXiv:2508.17518, v2 January 2026):** First systematic study of LLVM optimizations on RISC Zero and SP1, showing Loop-Invariant Code Motion (`LICM`) increases paging cycles by 32% on average and slows proving by up to 2.7x on RISC Zero and 1.7x on SP1. ([arXiv](https://arxiv.org/abs/2508.17518))

[^28]: **Craig Gentry, *"A Fully Homomorphic Encryption Scheme,"* PhD Thesis, Stanford University and ACM STOC 2009:** Establishes the first general-circuit Fully Homomorphic Encryption construction via ideal lattices and bootstrapping. ([Stanford Cryptography](https://crypto.stanford.edu/craig/))

[^29]: **Ilaria Chillotti, Nicolas Gama, Mariya Georgieva, and Michelangelo Izabachène, *"TFHE: Fast Fully Homomorphic Encryption over the Torus,"* Journal of Cryptology (IACR ePrint 2018/421):** Formalizes fast torus-based LWE/RLWE programmable bootstrapping capable of evaluating arbitrary Boolean gates and lookup tables while refreshing noise. ([IACR ePrint](https://eprint.iacr.org/2018/421))

[^30]: **Zama, *"TFHE-rs: A Pure Rust Implementation of the TFHE Scheme":*** Production library supporting encrypted Boolean and integer arithmetic via programmable bootstrapping on CPU and GPU backends. ([GitHub](https://github.com/zama-ai/tfhe-rs))

[^31]: **Ahmad Al Badawi et al., *"OpenFHE: Open-Source Fully Homomorphic Encryption Library,"* WAHC 2022 (IACR ePrint 2022/915):** Open-source C++ FHE framework unifying CKKS, BGV, BFV, and TFHE/FHEW schemes with bootstrapping support. ([IACR ePrint](https://eprint.iacr.org/2022/915))

[^32]: **Jung Hee Cheon, Andrey Kim, Miran Kim, and Yong Soo Song, *"Homomorphic Encryption for Arithmetic of Approximate Numbers,"* ASIACRYPT 2017 (IACR ePrint 2016/421):** Introduces the CKKS scheme for SIMD approximate fixed-point vector arithmetic over packed RLWE ciphertexts. ([IACR ePrint](https://eprint.iacr.org/2016/421))

[^33]: **Aayush Jain, Huijia Lin, and Amit Sahai, *"Indistinguishability Obfuscation from Well-Founded Assumptions,"* ACM STOC 2021 (IACR ePrint 2020/1001):** Proves the mathematical existence of general-circuit indistinguishability obfuscation from sub-exponential LWE, LPN, PRGs in `NC^0`, and SXDH on bilinear groups. ([IACR ePrint](https://eprint.iacr.org/2020/1001))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
