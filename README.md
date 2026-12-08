# Faster signing for Practical Quantum Safe Bitcoin

[Practical Quantum Safe Bitcoin](https://github.com/EspressoSystems/PQSB) (PQSB), by Espresso Systems, keeps a coin safe against quantum computers today, with no soft fork. The price is paid at spend time: the signer has to grind. This repository shortens that grind further than their updated paper, at the same security.

<p align="center"><img src="assets/signing-lines.png" width="620" alt="PQSB signing time on an M1 Max laptop: original paper, updated paper and further optimization"></p>

| Spend path | Security | Updated paper | This repository | Gain |
|---|---|---|---|---|
| Public mempool (segwit) | 80 bits | 1.1 s | 0.11 s | about 10x |
| Direct to miner (legacy) | 124 bits | 20 s | 0.26 s | about 75x |

Expected time on one M1 Max laptop: expected tries divided by the tries per second each solver reaches, the way their own chart is drawn.

## How a spend works

```mermaid
flowchart LR
    A["Vary the transaction"] --> B["It turns into 8 numbers"]
    B --> C{"Is each number<br>next to a secret?"}
    C -- "no, try again" --> A
    C -- "yes" --> D["Reveal those 8 secrets<br>and broadcast"]
```

- The script holds a list of **commitments**. Each one is the hash of a secret number.
- A **try** is one variation of the transaction. It turns into 8 numbers, one for each of the 8 **positions**.
- A try passes only if every one of the 8 numbers lands in a narrow window next to one of the secrets.

**Signing time = number of tries x time per try.** Ideas 1 and 2 cut the number of tries. Idea 3 cuts the time per try.

## Public mempool: where the 10x comes from

| | Idea | What it changes | Gain |
|---|---|---|---|
| 1 | One shared CHECKMULTISIG | The script | 1.6x fewer tries |
| 2 | Smaller pins | The script | 2.1x fewer tries |
| 3 | A grinder that does not search | The wallet and the grinder | About 3x more tries per second on a GPU |
| | **Together** | | **About 10x** |

### 1. One shared CHECKMULTISIG

<p align="center"><img src="assets/idea-1-opcodes.png" width="720" alt="How each script spends its 201 opcodes. Updated paper: 88 on signature checks, 61 on lookups and pins, 51 on clearing the list, 113 commitments. Further optimization: 81, 65 and 54, 120 commitments."></p>

- A longer list of commitments means fewer tries, because every try has more secrets to land next to.
- The list cannot grow freely. Bitcoin allows 201 opcodes per script, and both scripts use all of them.
- Each of the 8 positions needs four signature checks. Their script does them position by position, 88 opcodes in total.
- Here one 14-key CHECKMULTISIG does 14 of the 32 checks at once, which brings the total to 81.
- The 7 opcodes saved make room for a longer list, 120 commitments instead of 113, and for the extra pin of idea 2.

### 2. Smaller pins

<p align="center"><img src="assets/idea-2-pins.png" width="720" alt="Pin layouts over the 8 positions. Updated paper: 3 pins, one over 3 positions, keeps 33% of the signer's tries. Further optimization: 4 pins, at most 2 positions each, keeps 70%."></p>

- A spend reveals 8 secrets, and a forger would like to reuse them in a different order.
- A **pin** prevents that. It ties the positions of a few secrets to one more commitment, so a reordered spend no longer passes.
- Pins also cost the honest signer. They reject every try where two pins conflict, or where more than one order would pass.
- Their layout has three pins, one of them over three positions, each checked before its lookups. It rejects 67% of the signer's tries.
- This layout has four pins, none over more than two positions, checked after the lookups. It rejects 30%.

### 3. A grinder that does not search

<p align="center"><img src="assets/idea-3-slots.png" width="720" alt="Every secret is a 256-bit number: 8 bits of slot number, a 1, 47 zeros and 200 random bits. The number range is cut into 120 slots with one secret at the middle of each. A try whose top 8 bits say 73 can only match the secret in slot 73."></p>

Every secret is a 256-bit number, and the wallet builds all of them the same way:

| Bits | What they hold |
|---|---|
| 8 | The slot number, 1 to 120. Each secret gets its own slot of the number range. |
| 1 | Always 1. This is the halfway point of the slot. |
| 47 | Always 0. Together with the 1, this puts every secret at the middle of its slot. |
| 200 | Random. This is what keeps the secret a secret: more random bits than the 160-bit hash that hides it. |
| **256** | |

A try passes only if its number lands in a narrow window next to a secret. With this layout, that means next to the middle of a slot. So the grinder asks two cheap questions of every try:

1. **Is it at the middle of a slot?** The middle looks the same in all 120 slots, so this is one comparison and needs no secret. Almost every try stops here.
2. **Is that slot in use?** The top 8 bits name the slot. One lookup in a small table answers it.

- Without this layout, the grinder would compare each try with all 120 secrets, or search a sorted list of them.
- The script does not change, only how the wallet picks its secrets and how the grinder runs.
- Together with hashing the fixed part of the transaction only once, this gives about 3x more tries per second on this laptop's GPU, and about 1.1x on its CPU.

### Side by side at 80 bits

| | Updated paper | This repository |
|---|---|---|
| Commitments | 113 | 120 |
| Pins | 3 | 4 |
| Tries the pins keep | 33% | 70% |
| Expected tries | 185 million | 53 million |
| Tries per second on the laptop | 170 million | 483 million |
| Expected time | 1.1 s | 0.11 s |
| Spend size | 1,223 vB | 1,272 vB |
| Forgery work | 2^80 | 2^80 |

Ideas 1 and 2 are in the script, so they hold on any machine. Both scripts use HASH160 as a two-step hash chain, the idea from their update.

## Direct to miner: where the 75x comes from

Their update left this path as it was.

| Step | What it does | Time |
|---|---|---|
| Updated paper | | 20 s |
| 4. A faster solver on their unchanged script | Work that many tries share is computed once | 1.2 s |
| 5. A script that fails fast | Three light filters run before the two heavy checks, so most wrong tries cost almost nothing | 0.26 s |

Still 124 bits.

## Security

- **What the bits mean.** The hash work a forger needs once ECDSA is broken, the same measure as the paper.
- **Co-signature.** Both paths keep an ordinary ECDSA signature on top.
- **One signature per vault.** Fund each vault once and sign for it once. If the spend has to be sent again, rebroadcast the same signed transaction: signing again opens different secrets and lowers the security. To bump the fee, add a child transaction. A spend makes the script public, so do not send coins to that address again.
- **A random nonce in every spend.** On both paths the signer adds an output with 32 random bytes when it signs. A forger who chose the transaction to be signed is then no better off than one who only sees the spend.
- **No head start on the public-mempool path.** The segwit script also ends in secret random bytes, so no forgery work on a fresh vault can start before its spend is public. Segwit vaults made before those bytes were added should be moved to new ones. The direct-to-miner script is public from funding, as in the paper, so that work can start early; the total is not lower.
- **Research code.** It has not had an outside audit. Do not use it with real funds.

### The other levels in the chart

| Level | Status |
|---|---|
| 80 bits | Ships. `make test` grinds a real spend and verifies it. |
| 64, 72, 88 and 96 bits | The same script with the window at one position made wider or narrower. Compiled, not run end to end. |

A level is set by how narrow the window is at one of the 8 positions. One byte narrower is 8 more bits, which is 256x more work for a forger and 256x more tries for the signer. Only a few bytes of the script differ between levels, so it stays at 201 opcodes and the same size at every level, and the lines in the chart are straight. The paper's levels work the same way.

## Run it

macOS on Apple Silicon, Xcode command line tools, Python 3.10 or newer, and libsecp256k1 (`brew install secp256k1 pkg-config`). No pip packages.

```bash
make all
make test
```

```bash
cd segwit
python3 demo_segwit.py --profile cs-flat120-h8 --backend coop

cd ../bare_legacy
python3 demo_legacy.py --profile k5-124b-cs --backend gpu
```

## Layout

- `segwit/` is the public-mempool path.
- `bare_legacy/` is the direct-to-miner path.
- `assets/` holds the figures.
