---
title: "A Rewrite Without Bug Parity Is an Outage"
date: 2026-12-13 22:00:00 -0800
categories: [Systems, Compilers]
tags: [rust, c, abi, rewrites, bug-parity, compatibility, elf, systems-engineering, compilers]
mermaid: true
---

Here is a nine-line 32-bit FNV-1a hash function pulled from the shard router of a C storage proxy:

```c
#include <stddef.h>
#include <stdint.h>

// 1. Legacy C shard router: 32-bit FNV-1a over an arbitrary key buffer.
uint32_t fnv1a_c(const char *key, size_t len) {
    uint32_t h = 0x811c9dc5u;
    for (size_t i = 0; i < len; i++) {
        h ^= key[i];
        h *= 0x01000193u;
    }
    return h;
}
```

A team decides to rewrite the proxy in Rust. Nobody touches the shard math. The engineer reads the FNV-1a specification,[^1] writes clean, zero-copy Rust over `&[u8]`, uses `.wrapping_mul` so debug and hardened builds never panic on 32-bit modular overflow, and checks every official FNV test vector:

```rust
// 1. Idiomatic, spec-compliant 32-bit FNV-1a in Rust.
pub fn fnv1a_rust(key: &[u8]) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for &b in key {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}
```

Compile both functions on an Apple Silicon Mac (or an x86-64 Linux server) with Clang 22.1.4 at `-O2 -fno-unroll-loops` and `rustc 1.95.0 -O`. The two inner loops are instruction-for-instruction identical except for one letter in the load mnemonic:

```assembly
; Clang 22.1.4 (arm64-apple-darwin)        ; rustc 1.95.0 (arm64-apple-darwin)
LBB0_2:                                    LBB0_2:
    ldrsb   w10, [x8], #1                      ldrb    w10, [x8], #1
    eor     w10, w0, w10                       eor     w10, w0, w10
    mul     w0, w10, w9                        mul     w0, w10, w9
    subs    x1, x1, #1                         subs    x1, x1, #1
    b.ne    LBB0_2                             b.ne    LBB0_2
```

On x86-64 Linux, Clang emits `movsbl (%rdi,%rcx), %edx` where `rustc` emits `movzbl`. In C, the signedness of plain `char` is implementation-defined by the target psABI: signed on System V x86-64 and Darwin arm64, unsigned on AArch64 Linux.[^2] In `fnv1a_c`, `key[i]` is a `signed char`. Under C's integer promotions, any byte with its high bit set (`0x80..=0xff`) sign-extends to a negative 32-bit `int` (`0xffffff80..=0xffffffff`) before `^=` XORs all 24 upper bits of the hash accumulator.

`fnv1a_c` has been violating the FNV-1a specification since the day it was written. `fnv1a_rust` fixed the bug. Now run both functions side by side against the test suite and against production tenant keys:

| Key | `fnv1a_c` | `fnv1a_rust` | `h & 15` (C / Rust) | `h >> 28` (C / Rust) | `h % 17` (C / Rust) |
| --- | --- | --- | --- | --- | --- |
| `""` | `0x811c9dc5` | `0x811c9dc5` | `5` / `5` | `8` / `8` | `1` / `1` |
| `"foobar"` | `0xbf9cf968` | `0xbf9cf968` | `8` / `8` | `11` / `11` | `3` / `3` |
| `"tenant:acme"` | `0xa7d49747` | `0xa7d49747` | `7` / `7` | `10` / `10` | `6` / `6` |
| `"tenant:café"` | `0x1f2b6491` | `0xe25b9891` | **`1` / `1`** | **`1` / `14`** | **`13` / `2`** |
| `"tenant:müller"` | `0x01563434` | `0x342bfe34` | **`4` / `4`** | **`0` / `3`** | **`4` / `10`** |

Look at column four (`h & 15`). Even if an engineer thought to include UTF-8 keys like `"tenant:café"` and `"tenant:müller"` in a local 16-shard integration test using a power-of-two bitmask, **every single test still passes.** Sign-extension only flips bits `8..31` (`^= 0xffffff00`). In 2-adic arithmetic modulo 2³², multiplication never propagates high bits downward into low bits: `(h ^ 0xffffff00) * P` and `h * P` share the exact same bottom eight bits (`0x91` and `0x34`) forever.

Then the binary rolls out in front of a 17-partition persistent storage cluster (`h % 17`) or a consistent-hash ring that slices the top bits (`h >> 28`). Ninety-four percent of traffic uses pure ASCII keys and lands on the right disk. The six percent of keys carrying UTF-8 customer names or raw binary UUID bytes jump from partition `13` to partition `2`, and from ring slice `1` to `14`. Reads for existing European and Latin American tenants return `404`. Writes succeed against the new partition, silently splitting mutable tenant state across two shards before an alert ever fires.

This exact sign-extension bug has trapped real Rust ports twice. In Meta's `fastText` C++ library, `Dictionary::hash` computed 32-bit FNV-1a over `std::string` (`h = h ^ uint32_t(str[i])`), sign-extending UTF-8 bytes on x86. When `finalfusion` author Daniël de Kok hit the mismatch while reimplementing `fastText` in Rust (`fastText#539`), Meta could not change the cast to `uint8_t` without invalidating every published pretrained `.bin` model across 157 languages. C++ locked the x86 bug in permanently as `uint32_t(int8_t(str[i]))`, and Rust ports had to replicate `byte as i8 as u32`.[^3] ScyllaDB's Rust driver team hit the distributed-sharding twin of the same bug against Apache Cassandra's `Murmur3Partitioner`, which ran MurmurHash3 over signed Java `byte` and `long` values without `& 0xff` masking. Plugging an off-the-shelf unsigned Rust Murmur3 crate into `scylla-rust-driver` routed roughly 30% of token-aware shard queries to the wrong database node until the team threw the standard crate out and rewrote Murmur3 by hand with signed arithmetic.[^3]

On social media, rewriting existing infrastructure into Rust gets pitched as a clean upgrade. You delete undefined behavior, enforce ownership at compile time, and ship fewer memory-safety CVEs. In a greenfield service with zero existing callers, that pitch holds up.

Production infrastructure is never greenfield. Once a binary has sat underneath other systems for ten years, its written specification is fiction. Its real contract is its complete observable transition table, bugs included.[^4] Dependent services, on-disk formats, retry timers, and deployment scripts have all evolved to fit the exact contours of the old binary's mistakes. When you rewrite infrastructure and fix bugs along the way, you think you paid down technical debt. What you actually shipped is an unannounced breaking change without bug parity.

```mermaid
flowchart TD
    subgraph LEGACY["Legacy C / Lua Binary (Load-Bearing Slack)"]
        L1["signed char promotion & wrapping casts"]
        L2["char* opaque byte passthrough"]
        L3["Seek-back / unbuffered POSIX fd cursors"]
        L4["Soft error returns (-1 -> default zero state)"]
        L5["25 ms CPU cost & OS-preempted threads"]
    end

    subgraph REWRITE["Idiomatic Rust Rewrite ('Doing the Right Thing')"]
        R1["u8 zero-extension & checked domain math"]
        R2["&str UTF-8 & visible-ASCII HeaderValue types"]
        R3["8 KiB BufReader over shared kernel struct file"]
        R4["Result::Err + .unwrap() worker panic"]
        R5["Sub-ms async burst & cooperative polling"]
    end

    subgraph OUTAGE["Downstream Production Failure"]
        O1["Silent shard split-brain on bytes >= 0x80"]
        O2["HTTP 400 / poison-pilled Kafka ingestion queues"]
        O3["Truncated payloads & broken .run installers"]
        O4["Single bad config push triggers global HTTP 5xx"]
        O5["Replica read-before-write & heartbeat timeouts"]
    end

    L1 --> R1 --> O1
    L2 --> R2 --> O2
    L3 --> R3 --> O3
    L4 --> R4 --> O4
    L5 --> R5 --> O5
```

## Why idiomatic Rust actively fights bug parity

Porting C to C++ or Python to Go rarely forces you to clean up data representations you didn't mean to touch. You can keep passing raw byte slices around as strings, keep ignoring non-fatal return codes, and keep letting integer widths convert implicitly.

Rust refuses to let you stay sloppy in the same places C was sloppy. That strictness is the whole reason people choose Rust, and it is also a trap during a drop-in migration. Every idiomatic type in the Rust standard library and ecosystem silently **upgrades weak runtime conventions into hard structural rejections**.

Start with `const char *`. A C string pointer is not text. It is an array of uninterpreted octets terminated by `0x00` (or paired with a `size_t` length). For thirty years, C proxies, log shippers, database drivers, and key-value stores forwarded `char *` payloads without inspecting a single encoding bit. Upstream producers took full advantage of that blindness: legacy MySQL tables configured with `latin1_swedish_ci` emit `"S\xe3o Paulo"` (`0xe3` instead of UTF-8 `0xc3 0xa3`), Windows telemetry agents leak Windows-1252 smart quotes (`0x93`), and Java or JavaScript encoders occasionally serialize unpaired UTF-16 surrogates.

Model that payload field as `String` or `&str` in a Rust rewrite, and `std::str::from_utf8` enforces global UTF-8 validity as a memory-safety invariant (violating UTF-8 in a `&str` is instant undefined behavior in Rust). Run `rustc 1.95.0` on a two-field payload carrying Latin-1 `"S\xe3o Paulo"` and a valid UTF-8 HTTP header `"Café"`:

```rust
// 1. Mirrors `http::HeaderValue::to_str`: permits only visible ASCII (0x20..=0x7e) and HTAB.
pub fn header_to_str(bytes: &[u8]) -> Result<&str, &'static str> {
    if bytes.iter().all(|&b| (0x20..=0x7e).contains(&b) || b == b'\t') {
        Ok(unsafe { std::str::from_utf8_unchecked(bytes) })
    } else {
        Err("opaque non-visible-ASCII octets in header")
    }
}

fn main() {
    let latin1_city = b"S\xe3o Paulo";
    println!("UTF-8 decode: {:?}", std::str::from_utf8(latin1_city));

    let utf8_header = "Café".as_bytes(); // [0x43, 0x61, 0x66, 0xc3, 0xa9]
    println!(
        "is UTF-8: {}, header_to_str: {:?}",
        std::str::from_utf8(utf8_header).is_ok(),
        header_to_str(utf8_header)
    );
}
```

Both checks fail:

```text
UTF-8 decode: Err(Utf8Error { valid_up_to: 1, error_len: Some(1) })
is UTF-8: true, header_to_str: Err("opaque non-visible-ASCII octets in header")
```

The second line catches experienced engineers off guard every single month. In Rust's foundational `http` crate (underneath `hyper`, `axum`, `tonic`, and `reqwest`), `HeaderValue::from_bytes` accepts opaque `obs-text` bytes (`0x80..=0xff`) per RFC 9110 §5.5.[^5] Yet almost every Rust middleware extracts header strings by calling `HeaderValue::to_str()`. And `to_str()` does *not* decode UTF-8. It rejects every byte outside visible ASCII (`0x20..=0x7e` and `\t`). Even valid UTF-8 `"Café"` inside `X-Filename: Café.pdf` returns `Err(ToStrError)`. Rewrite a C or Go API gateway in `axum`, write `let name = headers.get("x-filename")?.to_str().map_err(|_| StatusCode::BAD_REQUEST)?;`, and you just broke valid UTF-8 clients that worked for years.

This friction between type-enforced protocol purity and wild-internet slop is why `curl` deleted its Rust HTTP backend. Beginning in 2020, with funding from ISRG/Prossimo, Sean McArthur (`hyper`'s creator) and Daniel Stenberg worked to integrate `hyper` as a memory-safe HTTP/1 and HTTP/2 engine inside `libcurl`. Four years later, in December 2024 ahead of `curl 8.12`, Stenberg removed the entire `hyper` backend.[^6]

Part of the problem was demand: C callers did not build `--with-hyper`, and Rust callers just used `hyper` directly. Below the FFI glue sat a direct conflict over bug parity. `hyper` and `httparse` reject malformed HTTP framing by construction: NUL bytes inside header values, bare `\n` line terminators without `\r`, leading whitespace on the first response header, and ambiguous HTTP/0.9 headerless streams. `libcurl` has spent twenty-six years bending over backwards to talk to unpatched embedded routers, industrial cameras, and corporate middleboxes that emit every single one of those RFC violations in production. Every time `hyper` returned a parse error on broken wire output, `hyper` was faithful to the IETF standard, and `libcurl` failed its own regression suite. `hyper` had no reason to pollute a clean Rust state machine with dozens of legacy leniency switches. And `curl` refused to break callers relying on twenty-six years of permissive parsing.

Compare `hyper`'s fate inside `curl` with `rustls`, which `curl` kept and actively expanded through 2025 and 2026.[^6] That contrast shows where strictness helps and where it hurts. TLS 1.2 and TLS 1.3 exist to fail closed when an endpoint sends non-compliant handshake state. Nobody wants a permissive X.509 or AEAD parser. HTTP/1.1 framing sits under forty years of broken middleboxes where permissive slop *is* interoperability.

## Failure-mode parity and the blast radius of `.unwrap()`

Input acceptance is half of behavioral parity. The other half is **failure-mode parity**: what the process keeps doing after an internal invariant breaks.

Cloudflare ran an unplanned comparison on failure-mode parity across two production outages seventeen days apart in late 2025, while migrating traffic from its legacy **FL1** edge proxy (NGINX C plus LuaJIT) to **FL2**, its Rust rewrite built on the Oxy framework.

On November 18, 2025 at 11:05 UTC, a routine ClickHouse permissions change altered what a metadata query could see.[^7] Cloudflare's Bot Management pipeline generated an ML feature configuration file every five minutes by querying ClickHouse's `system.columns` without filtering on `database`:

```sql
SELECT name, type
FROM system.columns
WHERE table = 'http_requests_features'
ORDER BY name;
```

Once the new ClickHouse grants exposed both the `default` database and an underlying `r0` shard schema, that query returned duplicate rows, inflating the generated feature file from roughly 60 features past 200 features. Both FL1 and FL2 preallocated fixed memory for a maximum of 200 Bot Management features so worker threads would never allocate on the hot request path. Within minutes, the oversized configuration file landed on both proxy fleets worldwide.

FL1 and FL2 disagreed completely on what exceeding slot 200 meant. You can reproduce the structural difference between the two error models in thirty lines of C and Rust:

```c
// 1. Legacy C / FFI style: soft failure code, zeroed feature count, worker stays alive.
#define MAX_FEATURES 200

struct BotEngine {
    uint32_t count;
    float weights[MAX_FEATURES];
};

int load_features_c(struct BotEngine *eng, const float *in, size_t n) {
    if (n > MAX_FEATURES) {
        eng->count = 0;      // 2. Degrade subsystem to empty state.
        return -1;
    }
    for (size_t i = 0; i < n; i++) eng->weights[i] = in[i];
    eng->count = (uint32_t)n;
    return 0;
}
```

Now look at the clean, idiomatic Rust port when the caller assumes internally generated control-plane files always obey the 200-slot ceiling:

```rust
const MAX_FEATURES: usize = 200;

#[derive(Debug)]
pub enum ConfigError {
    TooManyFeatures { got: usize, max: usize },
}

pub struct BotEngine {
    count: usize,
    weights: [f32; MAX_FEATURES],
}

impl BotEngine {
    // 1. Domain boundary modeled cleanly as a typed Result.
    pub fn load(input: &[f32]) -> Result<Self, ConfigError> {
        if input.len() > MAX_FEATURES {
            return Err(ConfigError::TooManyFeatures {
                got: input.len(),
                max: MAX_FEATURES,
            });
        }
        let mut weights = [0.0; MAX_FEATURES];
        weights[..input.len()].copy_from_slice(input);
        Ok(Self { count: input.len(), weights })
    }
}

// 2. Worker reload path trusts internal config and unwraps.
fn reload_worker(pushed_features: &[f32]) -> BotEngine {
    BotEngine::load(pushed_features).unwrap()
}
```

On November 18, FL1 did not return HTTP 5xx responses.[^7] It failed to load the oversized feature set and degraded to outputting a bot score of `0`. That still hurt customers who had configured firewall rules blocking `bot_score == 0`, causing false-positive blocks on human traffic, while leaving core HTTP routing intact for everyone else.

FL2 returned `Result::Err` when the feature count crossed 200, hit `.unwrap()`, and panicked the proxy worker thread:

```text
thread fl2_worker_thread panicked: called Result::unwrap() on an Err value
```

Terminating `fl2_worker_thread` turned a corrupted auxiliary ML configuration file into hours of HTTP 5xx errors across major internet properties until the bad file propagation was halted and rolled back.[^7]

Seventeen days later, on December 5, 2025, the failure arrow pointed the other way.[^8] While rolling out emergency WAF mitigations for a React Server Components vulnerability (CVE-2025-55182), engineers flipped a global killswitch that disabled a rule carrying an `execute` action. Inside FL1's dynamic Lua ruleset evaluator, a years-old code path indexed `.execute` without checking whether the killswitch had left the object `nil`:

```text
attempt to index field 'execute' (a nil value)
```

Twenty-eight percent of HTTP traffic served by FL1 threw HTTP 500 errors for twenty-five minutes. **FL2 took zero errors.** Rust's type system had forced `Option` handling on that optional rule field at compile time, making the `nil` dereference unrepresentable.

Read together, those two outages separate memory safety from operational parity. Rust eliminated the accidental `nil` bug on December 5. And Rust widened the outage on November 18 because the rewrite changed a subsystem's failure mode from *degrade-to-zero* into *abort-the-worker*. Memory safety prevents out-of-bounds reads when feature #201 arrives. It says nothing about whether feature #201 should drop one optional ML signal or kill the HTTP worker thread serving every tenant on the box. I hate seeing `.unwrap()` or `.expect("validated by control plane")` on a data-plane worker thread. Internal control planes lie constantly. In the old C and Lua stack, an ignored error return accidentally acted as a bulkhead.

## When fixing a security wart breaks the fleet

Cloudflare owns both ends of its proxy and control plane. Operating-system distributions do not. When you rewrite foundational Unix userland binaries in Rust and ship them as `/usr/bin` defaults, your callers are thirty years of shell scripts, driver installers, cron jobs, and configuration-management engines written by strangers.

Ubuntu 25.10 ("Questing Quokka") made that swap in October 2025, replacing Todd Miller's C `sudo` with `sudo-rs` and GNU `coreutils` with `uutils/coreutils`. Within weeks, three distinct parity failures surfaced across production and desktop fleets, and the most instructive one happened because `sudo-rs` deliberately *fixed* a thirty-year-old security wart.

### 1. Hardening `sudo -p` broke Ansible privilege escalation

In traditional C `sudo`, passing `-p prompt` (or setting `SUDO_PROMPT`) replaces the entire password prompt string verbatim. From a local threat-modeling standpoint, unrestricted prompt replacement is a real spoofing hazard. An unprivileged script in a developer's path can invoke `sudo -p "Enter SSH key passphrase for id_ed25519: "` or mimic a keyring dialog, tricking a user at a terminal into typing their login password without realizing `sudo` is asking for root privileges. While debating prompt customization in `sudo-rs#842`, the `sudo-rs` maintainers flagged this exact phishing vector.[^9]

So `sudo-rs` tightened the prompt boundary. Instead of emitting an arbitrary `-p` string raw, `sudo-rs` wrapped custom prompt text inside explicit `[sudo: ...]` brackets (`sudo-rs#1461`) so a human at a TTY could always see which binary was requesting credentials.[^9]

Except in modern server fleets, there isn't a human sitting at that PTY. **Ansible** is sitting there.

For over a decade, Ansible's `sudo` become plugin (`ansible/ansible#85837`) has solved a tricky multiplexing problem over SSH pseudo-terminals: distinguishing `sudo`'s password prompt from random banner noise printed by `.bashrc`, PAM modules, or MOTD scripts. Ansible generates a per-invocation random correlation key, invokes `sudo -p "[sudo via ansible, key=<random>] password:"`, and checks incoming PTY bytes with `startswith` for that exact string before writing the sudo password to standard input.

When `sudo-rs` wrapped `-p` in `[sudo: ...]`, `startswith("[sudo via ansible, ...")` stopped matching. Every Ansible playbook targeting Ubuntu 25.10 without `NOPASSWD` hung on privilege escalation and died twelve seconds later:

```text
fatal: [host]: FAILED! => {"msg": "Timeout (12s) waiting for privilege escalation prompt: "}
```

Nobody did anything careless here. `sudo-rs` had a sound anti-phishing rationale for framing `-p`, and Ansible had a sound reason to inject a unique correlation token through `-p`. It did not matter. C `sudo`'s unrestricted prompt override had quietly served as an in-band RPC framing protocol across configuration management tools (`ansible`, `pyinfra`, custom `expect` harnesses) for fifteen years. Ansible ultimately had to patch `ansible-core` (`#86175`) specifically to recognize `sudo-rs`'s bracketed prompt format.[^9]

### 2. Shared kernel file offsets and the 8 KiB `BufReader` trap

Drop down from pseudo-terminals to standard input file descriptors, and idiomatic Rust breaks another invisible Unix contract.

Self-extracting Linux archives like NVIDIA `.run` GPU driver packages, VirtualBox guest installers, Unigine benchmarks, and bundles built with `makeself` concatenate a plain-text shell script header and a binary `tar.gz` payload into a single file. At extraction time, the script slices off its own header and streams the remaining bytes straight into `dd`, `gzip`, or `tar` over a shared input stream.

Consider the simplest POSIX compound redirection that reads a one-line header and hands the rest of the file to a decompressor:

```sh
{ read_header; tar -xzf -; } < installer.run
```

When the shell opens `installer.run` on file descriptor `0` and forks `read_header` followed by `tar`, both child processes inherit descriptors pointing to the **same kernel open file description** (`struct file` in Linux, `struct fileglob` in XNU). They share a single kernel file offset (`f_pos`).

A careful C utility (like GNU `head` or `sed -u`) knows it shares `f_pos` with whatever runs next in a compound command. If it reads a 512-byte chunk from `fd 0` to locate the first newline at byte 27, it calls `lseek(0, -(n - used), SEEK_CUR)` before exiting so `f_pos` rewinds right back to byte 27:

```c
#include <unistd.h>

// 1. Read a chunk, emit one header line, and rewind fd 0 over unconsumed bytes.
int main(void) {
    char buf[512];
    ssize_t n = read(0, buf, sizeof(buf));
    if (n <= 0) return 1;
    ssize_t used = 0;
    while (used < n && buf[used] != '\n') used++;
    if (used < n) used++;
    write(1, buf, (size_t)used);
    if (used < n) {
        lseek(0, -(off_t)(n - used), SEEK_CUR); // 2. Restore exact payload cursor.
    }
    return 0;
}
```

Now write the textbook Rust replacement every tutorial teaches:

```rust
use std::io::{self, BufRead, BufReader, Write};

fn main() -> io::Result<()> {
    // 1. BufReader pre-allocates DEFAULT_BUF_SIZE = 8192 bytes in user space.
    let mut reader = BufReader::new(io::stdin());
    let mut header = String::new();
    reader.read_line(&mut header)?;
    io::stdout().write_all(header.as_bytes())?;
    Ok(()) // 2. Dropping BufReader discards 8,165 unread bytes without lseek!
}
```

Build an 11 KiB synthetic `bundle.run` containing a 27-byte header (`ARCHIVE_V1_PAYLOAD_FOLLOWS\n`), a `gzip` payload starting with magic bytes `1f 8b 08 00`, and trailing blocks. Run both binaries on macOS with Clang 22.1.4 and `rustc 1.95.0`:

```text
$ { ./c_header; xxd -l 16; } < bundle.run
ARCHIVE_V1_PAYLOAD_FOLLOWS
00000000: 1f8b 0800 0000 0000 02ff edca b10d 8020  ...............

$ { ./rs_header; xxd -l 16; } < bundle.run
ARCHIVE_V1_PAYLOAD_FOLLOWS
00000000: 494c 494e 475f 4259 5445 5354 5241 494c  ILING_BYTESTRAIL
```

`BufReader::read_line` issued a single `read(0, buf, 8192)` syscall, copied 27 bytes into `header`, and dropped the other 8,165 bytes in Rust heap memory when `main` returned. When `xxd` (or `tar`) started, the kernel's `f_pos` sat at offset `8192`, completely past the compressed archive. On Ubuntu 25.10, subtle block-slicing, pipe buffering, and truncation divergences in `uutils` `dd` (`megastep/makeself#357`) hit this exact class of stream-positioning sensitivity inside `makeself`'s `MS_dd` pipeline, breaking `.run` installers with MD5 checksum mismatches until users either patched `uutils` or swapped back to `coreutils-from-gnu`.[^10]

### 3. Accepting a CLI flag without implementing it is worse than crashing

The quietest outage in Ubuntu 25.10's coreutils migration came from `date -r` (Launchpad bugs `LP #2127970` and `LP #2129660`).[^11]

GNU `date -r /path/to/file +%s` calls `stat(2)` on `/path/to/file` and formats its modification timestamp (`st_mtime`). Early Ubuntu 25.10 builds shipped a `uutils` `date` binary whose argument parser accepted `-r` / `--reference` cleanly and exited `0`, without wiring the flag up to read the file's `mtime`. Instead, `date -r <file> +%s` silently printed the **current system clock**.

Inside `/usr/lib/apt/apt.systemd.daily`, Ubuntu's background security updater computes how many seconds have elapsed since the last update check by subtracting `date -r /var/lib/apt/periodic/upgrade-stamp +%s` from `date +%s`. Because both invocations returned `now`, the delta evaluated to `0` on every systemd timer firing. Across Ubuntu 25.10 desktops, cloud VMs, and containers, `unattended-upgrades` concluded it had just run zero seconds ago and went back to sleep. Automatic security updates stopped running across an OS release whose headline feature was memory-safe security hardening.[^11]

Don't stub flags in an argument parser to make smoke tests turn green. Had `date -r` exited `2` with `unrecognized option`, `apt.systemd.daily` would have failed noisy in integration tests before release day. Mimicking the syntactic surface of a legacy tool without its state effect turns a loud missing feature into silent control-flow corruption.

## Timing is part of the contract, in both directions

Every failure above is about *what* bytes or exit codes come out of a process. Distributed systems also couple tightly to *when* those bytes come out. Drop a rewritten binary into a running service graph, shift its latency distribution in either direction, and you will break timing invariants that nobody ever wrote down in an architecture doc.

Everybody expects a slower rewrite to cause timeouts. What catches senior teams by surprise is that **making a service ten times faster** blows up production just as reliably.

### 1. When faster is a bug: load-bearing latency and lost backpressure

Take a standard two-service order or user-provisioning pipeline. Service A commits a row to a primary database and emits a Kafka notification. Asynchronous WAL replication from the primary to its read replicas lags by `10` to `15 ms`. Service B consumes the Kafka event and queries a read replica without passing a causal LSN or GTID wait token.

On paper, querying an asynchronous replica immediately after a write notification is a textbook race condition. Yet for five years in production, that bug never fired once. Why? Because the old Python or C++ implementation of Service B burned `28 ms` waking a worker, allocating JSON AST nodes, validating schemas, and opening a query cursor. Because `28 ms` beat `15 ms` almost everywhere in the latency distribution, the replica always had the WAL record applied by the time Service B asked. The old binary's CPU bloat was **load-bearing latency** masking a missing causal barrier.

Rewrite Service B in zero-copy Rust. Event deserialization and dispatch drop to `350 µs`. Now `0.35 ms` lands well ahead of the `15 ms` replication lag on nearly every message. Reads against the replica return zero rows. Service B concludes the referenced order does not exist, dead-letters valid transactions (or worse, writes a negative cache entry into Redis with a five-minute TTL), and returns clean `200 OK` metrics while corrupting business state.

Speedups also delete **accidental admission control**. By Little's Law (`L = λW`), a legacy C or Python ingestion tier with `64` worker threads spending `10 ms` of CPU per request has a hard physical throughput ceiling of `6,400 req/s`. Nobody ever configured a token bucket or concurrency semaphore in front of the downstream Postgres or `etcd` cluster (whose lock table saturates at `12,000 queries/s`) because the upstream tier always ran out of CPU first and buffered excess sockets in its kernel listen backlog.

Swap that tier for an async Rust service burning `0.5 ms` per request across tens of thousands of lightweight Tokio tasks. CPU utilization on the ingestion nodes drops by 80%, and the team celebrates. Twenty minutes later, a brief network blip clears and the Rust tier drains its backlog at `50,000 queries/s` straight into Postgres. Row-lock contention spikes query latency past client timeouts, clients retry immediately, and the amplified retry load pins the database at 100% CPU long after external traffic returns to normal. That is the exact trigger-and-amplification loop behind **metastable failures** in distributed systems.[^12] The legacy binary's inefficiency was functioning as an undocumented damper keeping the downstream database out of its collapse regime.

### 2. When a "faster" rewrite makes production slower: Nagle stalls and cooperative starvation

Timing surprises run the other direction too. A Rust port can win every in-memory Criterion microbenchmark by 5x and still degrade live RPC throughput or blow up p999 tail latency once real sockets and mixed workloads hit it.

The classic wire-level trap is splitting one buffered C `write(2)` into two unbuffered Rust writes. Legacy C network daemons usually format an RPC header and small body into a stack scratch buffer (`char pkt[1024]`) and flush it in one `write(fd, pkt, 58)` syscall. In a zero-copy Rust port, engineers often avoid that intermediate buffer copy by writing the header slice and payload slice separately onto a raw `std::net::TcpStream` or `tokio::net::TcpStream`:

```rust
// 1. Two separate write_all calls on an unbuffered socket: [42 bytes, 16 bytes].
stream.write_all(b"POST /rpc HTTP/1.1\r\nContent-Length: 16\r\n\r\n")?;
stream.write_all(b"{\"shard_id\":104}")?;
```

In both `std::net::TcpStream` and `tokio::net::TcpStream`, **`TCP_NODELAY` defaults to `false`**.[^13] On a cross-host socket, the 42-byte header leaves the NIC immediately. Because unacknowledged bytes are now in flight and the 16-byte body is smaller than one TCP MSS, **Nagle's algorithm** holds the second `write` inside the sender's kernel waiting for an ACK. Across the wire, the peer's kernel runs **TCP Delayed ACK** (`TCP_ATO_MIN = 40 ms` on Linux, up to `100 ms` on BSDs), holding off sending a bare ACK in hopes that the receiving application will write a reply soon so the ACK can piggyback. Meanwhile, the receiving application is blocked in `read()` waiting for those 16 body bytes before it can compute a reply.

Neither side moves until the receiver's 40 ms kernel Delayed-ACK timer expires. Single-connection throughput collapses from `3,000 req/s` to `25 req/s`, and `localhost` benchmarks routinely miss it because loopback interfaces use a `16` to `64 KiB` MTU and distinct quick-ACK heuristics. Wrapping the socket in `BufWriter` (coalescing `[42, 16]` back into a single `[58]`-byte `write` syscall), using `write_vectored` (`writev`), or calling `stream.set_nodelay(true)` eliminates the stall immediately.

The subtler tail-latency regression comes from trading **OS-preempted threads** for **cooperative `async` scheduling**, a structural visibility split close to the one I analyzed for inference engines in [Two Schedulers, One SLO]({% post_url 2026-08-20-two-schedulers-one-slo %}).

In a threaded C service, the OS kernel preempts a CPU-bound thread on timer ticks so lightweight health checks and consensus heartbeats on sibling threads still run inside a few milliseconds. Rust `async` futures are cooperative: a task yields control of its worker OS thread **only when it reaches an `.await` point**.[^14] Unlike Go 1.14's signal-based `SIGURG` preemption, Tokio cannot preempt a running `poll()` call. Drop one synchronous `30 ms` burst inside an `async fn` (decompressing a `zstd` frame inline, parsing a multi-megabyte `serde_json` blob, or contending on a `std::sync::Mutex`), and that worker thread goes deaf until the synchronous call returns.

You can measure how sharply cooperative head-of-line blocking distorts tail latency in sixty lines of dependency-free Rust on `rustc 1.95.0`:

```rust
// 1. OS-preempted model: 32 concurrent 30 ms CPU spinners + 40 lightweight heartbeat probes.
// 2. Cooperative async model: 4 worker threads polling a shared run queue where just
//    4 non-yielding 30 ms futures land ahead of 40 lightweight heartbeat futures.
for _ in 0..4 {
    q.push_back(Box::pin(async move {
        spin_cpu(30); // Synchronous zstd / JSON work with zero .await yield points.
    }));
}
```

Compile with `rustc --edition=2024 -O` on an Apple Silicon Mac and compare the 40 heartbeat completion times across both schedulers:

```text
OS-preempted threads (32x30ms spinners + 40 heartbeats):        p50=7.99ms,  p99=8.06ms
4-worker cooperative async (4x30ms non-yielding + 40 heartbeats): p50=30.01ms, p99=30.01ms
```

Under **eight times heavier CPU load** (`32` concurrent `30 ms` spinners), OS preemption still delivers every heartbeat inside `8.1 ms`. On a 4-worker cooperative executor, **four** synchronous `30 ms` payloads pin all four worker threads at once, stalling every queued heartbeat past `30 ms` while the rest of the machine's cores sit idle. If an upstream Envoy mesh enforces a `15 ms` health-check timeout, or an embedded Raft / ZooKeeper session relies on `< 20 ms` lease heartbeats, a rewrite that cut average CPU utilization in half starts triggering pod restarts and leader-election storms whenever four large requests arrive together. Any synchronous CPU or blocking syscall work inside an async rewrite has to move off the reactor onto `spawn_blocking` or a dedicated `rayon` pool.[^14]

## Is a rewrite actually a good engineering bet?

Most rewrites celebrated on social media should never have been started.

That is not nostalgia for C. I have spent the past fourteen years watching C and C++ optimizers turn minor programmer slips into nasty vulnerabilities, and I just wrote four thousand words in [A Language Spec Has No Threat Model]({% post_url 2026-12-02-a-language-spec-has-no-threat-model %}) on how ISO C deletes defensive security checks behind your back. Memory-safe languages solve a real, expensive class of defects.

The mistake is treating memory safety as the whole reliability equation while pricing behavioral compatibility at zero.

In November 2026, after AI coding agents began producing whole-repository Rust translations of `curl` such as `urlx` (translating roughly 185,000 lines of C into 340,000 lines of Rust in three weeks), Daniel Stenberg published the actual vulnerability breakdown for `curl`.[^15] Out of 81 confirmed security vulnerabilities in `curl` up to November 2026, roughly 14 (17.3%) would likely have been prevented by Rust. The remaining 67 were logic flaws, credential-leak edge cases, redirect and state-machine bugs, and protocol mismatches. A rewrite either preserves those bugs or introduces fresh ones. Meanwhile, during the three weeks it took to generate a static Rust fork, upstream `curl` merged over 300 commits and more than 200 bug fixes.

A wholesale rewrite trades a **known, bounded defect surface** for an **unbounded parity surface** while freezing feature velocity against a moving target. Whether that trade makes engineering sense depends almost entirely on the shape of the boundary around the code:

| System profile | Examples | Rewrite verdict | Why |
| --- | --- | --- | --- |
| Untrusted binary media, font, or crypto parser behind a strict mathematical spec | `rav1d` (AV1), `rustls` (TLS 1.2/1.3), Android `fontations` | **Strong yes** | High memory-corruption exploit value, dense pointer arithmetic, and callers *want* malformed inputs rejected. |
| Permissive wire multiplexer or legacy OS userland glue with decades of callers | `libcurl` HTTP/1.1, GNU `coreutils`, `sudo` PTY prompts | **Trap (or years of parity tax)** | The real spec is decades of undocumented caller quirks. Strictness breaks downstream automation. |
| Stateful sharding, serialization, or on-disk storage router | Consistent-hash routers, WAL codecs, B-tree comparators | **Dangerous without FFI diffing** | Any bit-level divergence (like signed `char` or float rounding) silently corrupts or orphans persistent data. |
| Low-churn internal C daemon behind an authenticated boundary | Internal batch schedulers, legacy RPC bridges | **Leave it alone** | Compile with `-fsanitize=bounds,signed-integer-overflow`, sandbox it, and spend the headcount elsewhere. |

## Separating the clone from the cleanup

Sometimes you genuinely cannot leave the C binary alone. It sits directly on an untrusted internet socket, mutates complex concurrent state, and eats a quarter of your security team's fuzzing budget every year. You have to rewrite it.

When you do, enforce one rule: **never combine a language migration and a bug fix in the same deployment.**

Teams break this rule constantly because fixing an ugly quirk while you already have the file open feels responsible. Don't do this. Cloning a state machine into Rust and changing external contract semantics are two opposite operations. Bundle them together, and the moment a downstream service pages on-call at 3:00 AM, you lose fault isolation. You have to roll the entire Rust binary back to C just to restore one three-line legacy quirk.

Two concrete systems techniques keep a rewrite honest: **in-process FFI differential testing** during development, and **versioned dual-semantics** when retiring bugs afterward.

### 1. Link the old C binary straight into `cargo test` and your fuzzer

Unit tests translated by hand from C into Rust are worthless for bug parity. The engineer translating the test makes the exact same simplifying assumption as the engineer translating the function (testing ASCII `"foobar"` and skipping `0x80`).

You already have an executable oracle for the legacy system's undocumented quirks: **the compiled C object file itself.** Compile the legacy C function into a static archive (`liblegacy.a`), link it directly into your Rust test harness via `extern "C"`, and assert bit-for-bit equality across every byte pattern and fuzz input:

```rust
unsafe extern "C" {
    fn fnv1a_c(key: *const i8, len: usize) -> u32;
}

// 1. Deliberately preserves System V x86-64 / Darwin signed-char promotion
//    so existing persistent shard assignments do not move during migration.
//    DO NOT "fix" `b as i8 as i32` without running a full shard re-index.
pub fn fnv1a_sysv_signed_char_compat(key: &[u8]) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for &b in key {
        h ^= (b as i8 as i32) as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

fn main() {
    // 2. Exhaustive single-byte and multi-byte differential check against C.
    for b in 0u8..=255 {
        let input = [b];
        let legacy = unsafe { fnv1a_c(input.as_ptr().cast(), input.len()) };
        let port = fnv1a_sysv_signed_char_compat(&input);
        assert_eq!(legacy, port, "parity divergence on byte 0x{b:02x}");
    }
}
```

Compile `fnv_c.c` with Clang 22.1.4, archive it with `ar rcs libfnv_c.a fnv_c.o`, and link it against `rustc 1.95.0 -L . -l static=fnv_c`. Against the naive `fnv1a_rust` port from the top of this post, that loop panics in under a microsecond on byte `0x80` (`0x04f3b29f` in C versus `0x850b939f` in spec-compliant Rust). Against `fnv1a_sysv_signed_char_compat`, every byte sequence from `0x00` through `0xff` matches down to the bit. Better still, the Rust port makes the sign-extension rule *explicit and target-independent*, so moving the binary from x86-64 Linux to AArch64 Graviton will never silently flip `char` signedness under your feet.

The ugly name `fnv1a_sysv_signed_char_compat` is deliberate. Name every replicated bug loud and ugly in the new codebase. If you hide a compatibility shim behind a clean name like `fnv1a`, a well-meaning coworker six months from now will spot `(b as i8 as i32) as u32`, mutter *"who wrote this cast?"*, simplify it to `b as u32`, and trigger the exact outage you prevented.

### 2. Retire load-bearing bugs with versioned dual-semantics, not flag days

Once the Rust binary is serving 100% of production traffic at bit-exact bug parity, verified first by shadow-mirroring live requests, diffing status codes, headers, shard IDs, and error fallbacks, and capping outbound concurrency with explicit semaphores matched to the legacy service's throughput ceiling, you can finally decide which legacy bugs are worth retiring.

The GNU C Library learned how to retire a load-bearing bug the hard way in 2010 (`glibc 2.13` / `2.14`, Red Hat Bugzilla #638477).[^16] Under ISO C, passing overlapping buffers to `memcpy` is undefined behavior. Callers are supposed to use `memmove`. For decades, x86 `memcpy` copied upwards from low addresses to high addresses, accidentally behaving like `memmove` whenever `dst < src`. When `glibc` added an SSSE3 `memcpy` routine that copied *backwards* for pipeline throughput on newer Intel cores, Adobe Flash audio corrupted across Fedora 14 desktops and dozens of closed-source binaries broke.

When `glibc` maintainers initially pointed at the ISO C standard and blamed broken applications, Linus Torvalds tore the excuse apart on the bug tracker: users do not care what the C standard permits when an OS update corrupts working software.[^16]

`glibc`'s eventual technical fix is the exact blueprint for retiring any load-bearing bug without an outage: **versioned dual-semantics at the linker boundary**, the same mechanism I examined from the language side in [Visibility Is a Versioning Decision]({% post_url 2026-10-16-visibility-is-a-versioning-decision %}). Using ELF symbol versioning inside `libc.so.6`, `glibc 2.14` exported *two* implementations of `memcpy` simultaneously:

- **`memcpy@GLIBC_2.2.5`** (the unpinned historical symbol already recorded in existing ELF binaries) was aliased directly to overlap-safe `memmove`. Every pre-existing linked binary kept its accidental overlap guarantee untouched.
- **`memcpy@@GLIBC_2.14`** (the new default symbol bound at link time by freshly compiled programs) pointed to the fast, overlap-hostile SSSE3 routine, paired with tooling and sanitizers that could catch overlap bugs during active development.

Distributed systems and network services have the exact same versioned escape hatches if you choose to build them. If you want to migrate off `fnv1a_sysv_signed_char_compat` onto true unsigned FNV-1a, dual-read the new shard first and fall back to the legacy shard while a background scrubber re-keys non-ASCII records. If you want your new Rust HTTP service to reject non-UTF-8 payloads or enforce strict header grammar, expose that strictness on a `/v2` route or gate it behind shadow-mode telemetry that identifies every internal caller still sending Latin-1 bytes *before* turning warnings into `400 Bad Request`.

Rewriting C into Rust buys real guarantees against memory corruption. What `rustc` cannot see is the ten years of unrecorded compromises living outside your repository in your callers' scripts, databases, and retry loops. Respect the old binary's bugs long enough to clone them accurately, or production will remind you which behaviors were actually part of the spec.

---

## References

[^1]: **Glenn Fowler, Landon Curt Noll, Kiem-Phong Vo, Donald Eastlake 3rd, and Tony Hansen, *"The FNV Non-Cryptographic Hash Algorithm,"* IETF Internet-Draft (`draft-eastlake-fnv`).** Defines 32-bit FNV-1a over unsigned octets (`0x00..=0xff`) with offset basis `0x811c9dc5` and prime `0x01000193`, along with the standard ASCII test vectors (`""`, `"a"`, `"foobar"`). ([datatracker.ietf.org/doc/html/draft-eastlake-fnv](https://datatracker.ietf.org/doc/html/draft-eastlake-fnv))

[^2]: **ISO/IEC 9899:2024 (C23) §6.2.5 (*Types*) & §6.3.1.1 (*Integer promotions*); System V Application Binary Interface AMD64 Architecture Processor Supplement; Arm Procedure Call Standard for the Arm 64-bit Architecture (AAPCS64).** Plain `char` is signed (`[-128, 127]`) under System V x86-64 and Apple's Darwin arm64 ABI, and unsigned (`[0, 255]`) under AAPCS64 Linux, causing `char` array loads to emit `movsbl`/`ldrsb` versus `ldrb` under C's integer promotion rules. ([x86-64 psABI GitLab](https://gitlab.com/x86-psABIs/x86-64-ABI), [Arm AAPCS64](https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst))

[^3]: **Meta Research `fastText` Issue `#539` (*"Incorrect use of FNV-1a"* in `Dictionary::hash`), `finalfusion-rust`, and ScyllaDB `scylla-rust-driver` `Murmur3Partitioner` compatibility notes.** Documents how `fastText` locked in `uint32_t(int8_t(str[i]))` sign-extended 32-bit FNV-1a to preserve pretrained UTF-8 model compatibility across C++ and Rust ports, and how `scylla-rust-driver` had to replace standard unsigned MurmurHash3 with signed arithmetic after 30% of token-aware client shard lookups diverged from Cassandra's `Murmur3Partitioner`. ([github.com/facebookresearch/fastText/issues/539](https://github.com/facebookresearch/fastText/issues/539), [github.com/finalfusion/finalfusion-rust](https://github.com/finalfusion/finalfusion-rust), [ScyllaDB Rust Driver Engineering Post](https://www.scylladb.com/2021/02/17/scylladb-developer-hackathon-rust-driver/))

[^4]: **Hyrum Wright, *"Hyrum's Law,"* and Titus Winters, Tom Manshreck, and Hyrum Wright, *Software Engineering at Google*, O'Reilly, 2020 (Chapter 10: *Documentation* & Chapter 21: *Dependency Management*).** Formalizes the observation that with a sufficient number of users of an interface, every observable behavior of the implementation—including error timing, memory layout quirks, and defects—is depended on by downstream consumers regardless of the published contract. ([hyrumslaw.com](https://www.hyrumslaw.com/))

[^5]: **IETF RFC 9110 (*HTTP Semantics*) §5.5 (*Field Values*) and Rust `http` crate documentation (`http::header::HeaderValue::to_str`).** RFC 9110 retains `obs-text` (`0x80..=0xff`) as opaque octets in field values, while `HeaderValue::to_str` rejects any byte outside visible ASCII (`0x20..=0x7e`) and horizontal tab (`0x09`), returning `Err(ToStrError)` even on valid multi-byte UTF-8 sequences. ([rfc-editor.org/rfc/rfc9110#section-5.5](https://www.rfc-editor.org/rfc/rfc9110#section-5.5), [docs.rs/http — `HeaderValue::to_str`](https://docs.rs/http/latest/http/header/struct.HeaderValue.html#method.to_str))

[^6]: **Daniel Stenberg, *"dropping hyper,"* December 21, 2024.** Documents the removal of the experimental ISRG-sponsored Rust `hyper` HTTP backend ahead of `curl 8.12` after four years of integration work, contrasting `hyper`'s strict protocol parsing and lack of C-user adoption against `curl`'s twenty-six years of real-world HTTP compatibility requirements (while retaining `rustls` and `quiche` on cleaner boundaries). ([daniel.haxx.se/blog/2024/12/21/dropping-hyper/](https://daniel.haxx.se/blog/2024/12/21/dropping-hyper/))

[^7]: **Matthew Prince, *"Cloudflare outage on November 18, 2025,"* Cloudflare Blog, November 18, 2025.** Official postmortem detailing how a ClickHouse permission update caused an unfiltered `system.columns` query on `http_requests_features` to duplicate Bot Management features past the 200-slot preallocated limit, where legacy FL1 degraded to zeroed bot scores without HTTP 5xx errors while Rust-based FL2 panicked `fl2_worker_thread` on `Result::unwrap()`. ([blog.cloudflare.com/18-november-2025-outage/](https://blog.cloudflare.com/18-november-2025-outage/))

[^8]: **Cloudflare Blog, *"Cloudflare outage on December 5, 2025,"* December 5, 2025.** Postmortem of the 25-minute WAF outage during CVE-2025-55182 mitigation where a global killswitch triggered `attempt to index field 'execute' (a nil value)` in legacy FL1's Lua engine across 28% of HTTP traffic, while Rust-based FL2 remained unaffected due to compile-time `Option` handling. ([blog.cloudflare.com/cloudflare-outage-on-december-5-2025/](https://blog.cloudflare.com/cloudflare-outage-on-december-5-2025/))

[^9]: **Trifecta Tech Foundation `sudo-rs` Issues `#842` (*SUDO_PROMPT implementation request*) and `#1461` (*`-p/--prompt` behaviour breaks ansible*), and `ansible/ansible` Issue `#85837` / PR `#86175`.** Documents the anti-spoofing/phishing rationale around custom authentication prompts in `sudo-rs`, how wrapping `-p` output in `[sudo: ...]` broke Ansible's `startswith` privilege-escalation handshake (`Timeout (12s) waiting for privilege escalation prompt`), and the resulting `ansible-core` compatibility patch. ([github.com/trifectatechfoundation/sudo-rs/issues/1461](https://github.com/trifectatechfoundation/sudo-rs/issues/1461), [github.com/ansible/ansible/issues/85837](https://github.com/ansible/ansible/issues/85837))

[^10]: **Stéphane Peter (`megastep/makeself`), Issue `#357` (*"MD5 check fails with uutils dd on Ubuntu 25.10"*), and `uutils/coreutils` Issue `#9745`.** Tracks self-extracting `.run` archive corruption and MD5 validation failures when `makeself`'s `MS_dd` pipeline ran against `uutils` `dd` on Ubuntu 25.10. ([github.com/megastep/makeself/issues/357](https://github.com/megastep/makeself/issues/357), [github.com/uutils/coreutils/issues/9745](https://github.com/uutils/coreutils/issues/9745))

[^11]: **Ubuntu Launchpad Bugs `LP #2127970` and `LP #2129660` (`rust-coreutils` `date -r` / `unattended-upgrades` regression in Ubuntu 25.10).** Details how `uutils` `date` accepted `-r` without reading the reference file's modification timestamp, returning current wall-clock time so `apt.systemd.daily` computed zero elapsed seconds and silently halted automatic security updates. ([bugs.launchpad.net/ubuntu/+source/rust-coreutils/+bug/2127970](https://bugs.launchpad.net/ubuntu/+source/rust-coreutils/+bug/2127970), [bugs.launchpad.net/ubuntu/+source/unattended-upgrades/+bug/2129660](https://bugs.launchpad.net/ubuntu/+source/unattended-upgrades/+bug/2129660))

[^12]: **Nathan Bronson, Abutalib Aghayev, Aleksey Charapko, and Timothy Zhu, *"Metastable Failures in Distributed Systems,"* Workshop on Hot Topics in Operating Systems (HotOS XVIII), ACM, 2021; Lexiang Huang et al., *"Metastable Failures in the Wild,"* USENIX OSDI, 2022.** Formalizes how removing upstream bottlenecks or crossing capacity thresholds triggers work-amplification and retry feedback loops that hold a distributed cluster in permanent overload even after the trigger subsides. ([HotOS 2021 PDF](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf), [USENIX OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/huang-lexiang))

[^13]: **IETF RFC 9293 (*Transmission Control Protocol (TCP)*) §3.7.4 (*Nagle Algorithm*) & §4.2.3.2 (*When to Send an ACK Segment*); Rust Standard Library `std::net::TcpStream::set_nodelay`.** Documents the interaction between sub-MSS `write` buffering under Nagle's algorithm and receiver Delayed-ACK timers (`40 ms` `TCP_ATO_MIN` on Linux), alongside `TcpStream`'s default `TCP_NODELAY = false` socket state. ([rfc-editor.org/rfc/rfc9293](https://www.rfc-editor.org/rfc/rfc9293), [doc.rust-lang.org — `TcpStream::set_nodelay`](https://doc.rust-lang.org/std/net/struct.TcpStream.html#method.set_nodelay))

[^14]: **Alice Ryhl, *"Async: What is blocking?"* (`ryhl.io`, December 2020).** Explains cooperative task scheduling in Tokio, why synchronous CPU bursts or blocking syscalls without `.await` yield points pin executor worker OS threads and spike tail latency across unrelated tasks, and when to offload onto `tokio::task::spawn_blocking` or `rayon`. ([ryhl.io/blog/async-what-is-blocking/](https://ryhl.io/blog/async-what-is-blocking/))

[^15]: **Daniel Stenberg, *"Actual curl rewrites in rust,"* November 17, 2026.** Evaluates agent-generated Rust translations of `curl` (`urlx`), noting that only ~14 of 81 confirmed `curl` vulnerabilities (17.3%) would have been avoided by a memory-safe language while static rewrites immediately fell over 300 commits and 200+ bug fixes behind upstream maintenance. ([daniel.haxx.se/blog/2026/11/17/actual-curl-rewrites-in-rust/](https://daniel.haxx.se/blog/2026/11/17/actual-curl-rewrites-in-rust/))

[^16]: **Red Hat Bugzilla Bug `#638477` (*"strange sound on mp3 flash website"* — `glibc` backwards SSSE3 `memcpy` and Linus Torvalds commentary, 2010–2011).** Tracks user-space breakage after `glibc` introduced backwards-copying SSSE3 `memcpy`, Torvalds's critique of breaking working binaries over ISO C undefined-behavior technicalities, and `glibc 2.14`'s resolution via ELF symbol versioning (`memcpy@GLIBC_2.2.5` aliased to `memmove` alongside `memcpy@@GLIBC_2.14`). ([bugzilla.redhat.com/show_bug.cgi?id=638477](https://bugzilla.redhat.com/show_bug.cgi?id=638477))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Carbon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above. All C, Rust, and assembly listings were compiled and verified locally with Homebrew Clang/LLVM 22.1.4 and `rustc` 1.95.0 on macOS arm64.*
