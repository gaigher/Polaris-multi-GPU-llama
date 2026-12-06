# Plan — Optimiser PP / TG / VRAM sur 6× Polaris

**Statut (2026-11-16) :** priorités 1–4 + 4b/4c **closes** — MMQ + `-b 1024 -ub 256` + `--device` PCH/570 en dernier · **sans** tensor-split · `-tb` neutre. Hors TurboQuant / MoE (déjà avancés).  
**Principe :** optimiser **simultanément** débit de génération (TG), préremplissage (PP) et occupation VRAM. Un gain sur un axe peut dégrader fortement les deux autres.  
**Mode :** laboratoire d’expériences isolées (pas d’empilement de mods sans mesure).

**Référence plateforme :** Llama 3.3 70B Q4, `--split-mode layer`, ctx 25 600, 5× RX 580 + 1× RX 570, Windows Vulkan.  
**Campagnes séparées :** A = Llama 70B dense · B = GPT-OSS 120B MoE (S-23, `-t 8`, `--moe-cache off`).

Source externe : [doteyeso-ops/rx580-vulkan-fa-lds](https://github.com/doteyeso-ops/rx580-vulkan-fa-lds) — +13,36 % PP sur 1× RX 580.  
**Résultat local 6× Polaris (2026-11-02) :** matrice 4 builds → **MMQ +14,0 % PP**, FA ≈ 0, A+B ≤ MMQ. Détail : [`../bench_results/polaris-llama70-20261102-195848.summary.md`](../bench_results/polaris-llama70-20261102-195848.summary.md). Binaire de travail : `builds/mmq`.

---

## Objectifs triaxiaux

| Axe | Indicateur | Attention |
| --- | ---------- | --------- |
| **PP** | tok/s prompt (`prompt_per_second`) | Batchs, FA, MMQ, threads `-tb` |
| **TG** | tok/s génération (`predicted_per_second`) | Bande passante mémoire, quant, split, spéculation |
| **VRAM** | poids · KV · **temporaires** (séparer les 3) | `-np 1`, TQ, quant KV, `-b`/`-ub`, tensor-split |

### Protocole laboratoire (chaque expérience)

1. **Hypothèse** technique écrite.
2. **Une** modification isolée (binaire, flag, ordre GPU, ou patch).
3. Benchmark **référence** (même session si possible).
4. Benchmark **après**.
5. Comparer **PP · TG · VRAM** (et qualité si quant).
6. Verdict : **gain / neutre / régression** — puis garder ou jeter.

Méthode de mesure : **même session**, warm-up, ≥ 5 répétitions, variantes **alternées**, contrôle null si possible (même binaire, deux bras). Dérive inter-session mesurée ailleurs jusqu’à **+21,7 %** — ne pas comparer des builds testés à des jours différents.

Script : [`scripts/benchmark_polaris.ps1`](../scripts/benchmark_polaris.ps1).

---

## Priorité 1 — Patch Vulkan GCN (FA + MMQ) — FAIT

**Clos (2026-11-02).** Retenir MMQ seul. FA non utile sur Llama 70B (têtes trop petites pour la branche GCN). Les conditions existent dans TheTom `feature/turboquant-kv-cache` (`ggml-vulkan.cpp`).

### A. Flash Attention — LDS / occupancy

```diff
- if (... maxComputeSharedMemorySize == 65536) {
+ if (... maxComputeSharedMemorySize >= 32768) {
```

Sur Polaris, `maxComputeSharedMemorySize` = **32 768** (pilote AMD propriétaire). La condition `== 65536` **exclut** donc la branche GCN d’occupation FA. Avec `>= 32768`, la limitation d’occupation GCN (`n_rows <= 8`, `hsk >= 256`) peut s’appliquer.

**Caveat 70B :** Llama 3.3 70B a des têtes plus petites ; la branche GCN FA n’est pas forcément sollicitée. Mesurer quand même.

### B. MMQ — warptiles GCN sous pilote propriétaire

```diff
- if ((device->architecture == AMD_GCN) && (device->driver_id != vk::DriverId::eAmdProprietary)) {
+ if (device->architecture == AMD_GCN) {
```

Sous Windows + pilote propriétaire, le réglage warptile MMQ GCN est **aujourd’hui sauté**. C’est la piste la plus intéressante pour le 70B Q4 dense.

### Protocole 4 builds (ne pas confondre les hunks)

| Build | FA | MMQ | Patch |
| ----- | -- | --- | ----- |
| Référence | original | original | aucun |
| A | corrigé | original | `patches/gcn-fa-lds.patch` |
| B | original | corrigé | `patches/gcn-mmq-proprietary.patch` |
| A+B | corrigé | corrigé | `patches/gcn-fa-mmq-combined.patch` |

```powershell
.\scripts\appliquer_patch_gcn.ps1 -Variante fa      # build A
.\scripts\appliquer_patch_gcn.ps1 -Variante mmq     # build B
.\scripts\appliquer_patch_gcn.ps1 -Variante both    # build A+B
```

Mesurer Llama 70B **et** GPT-OSS séparément. L’essai externe porte sur Qwen MoE 1× RX 580 — confirmé en tendance sur 6× Polaris pour **MMQ** (+14 % PP), pas pour FA.

| Build | PP | TG | Verdict 70B 6 GPU |
| ----- | -- | -- | ----------------- |
| ref | 13,60 | 1,18 | baseline |
| fa | 13,55 (−0,4 %) | 1,19 | inutile |
| **mmq** | **15,51 (+14 %)** | 1,20 | **retenu** |
| both | 15,33 (+12,7 %) | 1,16 | ≤ mmq |

---

## Priorité 2 — Batchs PP (`-b` / `-ub` / `-t` / `-tb`) — FAIT (-b/-ub)

Sur le binaire **`builds/mmq`**. Banc 2026-11-12 (`polaris-llama70-20261112-115638`) : **retenir `-b 1024 -ub 256`** (PP 16,88, +1,7 % vs 2048:512). `4096:1024` −4,5 %. TG plat. `-tb` encore à balayer.

| Test | `-b` | `-ub` |
| ---- | ---- | ----- |
| Réf. | 2048 | 512 |
| A | 1024 | 256 |
| B | 2048 | 256 |
| C | 4096 | 512 |
| D | 4096 | 1024 |

`-tb` sur config retenue (PCH-last, 2026-11-16) : **quasi neutre** — meilleur micro `−tb 16` (+0,4 % PP). Détail : [`../bench_results/polaris-llama70-20261116-085511.summary.md`](../bench_results/polaris-llama70-20261116-085511.summary.md). Pas de balayage `-t` 12/16 (déjà moins bon en S-23 GPT-OSS).

Exposé aussi dans `lancer_70b_6gpu.ps1` (`-Batch`, `-UBatch`, `-Threads`, `-ThreadsBatch`).

---

## Priorité 3 — `--tensor-split` (répartition de couches) — FAIT

**Clos (2026-11-12).** Toujours en `--split-mode layer` (proportions de couches / KV, **pas** TP).

Banc `polaris-llama70-20261112-164924` sur MMQ + `1024:256` :

| Config | `--tensor-split` | PP | TG | Verdict |
| ------ | ---------------- | -- | -- | ------- |
| Auto | — | 16,80 | 1,189 | réf. |
| A | `0.85,1,1,1,1,1` | 16,91 (+0,7 %) | 1,216 | mieux |
| **B** | **`0.75,1,1,1,1,1`** | **17,05 (+1,5 %)** | **1,215** | **retenu** |
| C (ctrl V5) | `1,1,1,1,1,0.85` | 15,78 (−6 %) | 0,969 | à rejeter |

Hypothèse confirmée : alléger **Vulkan0 (RX 570)** détend la chaîne layer ; alléger une RX 580 (V5) régresse.

---

## Priorité 4 — Ordre PCIe / NUMA des GPU — FAIT

**Clos (2026-11-12).** Carte : [`../bench_results/pcie-topology-20261112-164949.md`](../bench_results/pcie-topology-20261112-164949.md).

Fait saillant : **Vulkan0 = RX 570 sur PCH C612 (Gen2 x1)** ; Vulkan1–5 = RX 580 sur root ports **CPU1 Gen3 x1** (risers). Aucun GPU natif sur CPU2.

Banc isolé (sans tensor-split) `polaris-llama70-20261112-190127` :

| Ordre | PP | TG | ΔPP |
| ----- | -- | -- | --- |
| `V0…V5` (réf.) | 16,88 | 1,19 | — |
| **`V1…V5,V0`** (570 en dernier) | **17,71** | **1,38** | **+4,9 %** (+16 % TG) |
| `V5…V0` | 17,59 | 1,38 | +4,3 % |

**Retenir** `--device Vulkan1,Vulkan2,Vulkan3,Vulkan4,Vulkan5,Vulkan0`. Déplacement physique 570→CPU1 optionnel plus tard (tout est x1 ; gain Gen2→Gen3 / sortie DMI).

---

## Priorité 5 — NUMA / bande passante RAM (campagne B — GPT-OSS) — FAIT (A/B/C)

**Clos A/B/C (2026-11-16).** Banc [`../bench_results/polaris-gptoss-20261116-171226.summary.md`](../bench_results/polaris-gptoss-20261116-171226.summary.md).

| Test | Config | PP | TG | Verdict |
| ---- | ------ | -- | -- | ------- |
| Réf. | S-23, sans `--numa` | **9,82** | **3,70** | **retenu** |
| A | `--numa distribute` | 6,46 (−34 %) | 3,36 | rejeter |
| B | `--numa isolate` | 6,65 (−32 %) | 3,77 (+2 %) | rejeter |
| C | isolate + affinité CPU 0–11 | 6,35 (−35 %) | 2,42 (−35 %) | rejeter |

**D/E** (interleave BIOS, préchargement experts) : encore optionnels — pas prioritaires après cette régression NUMA.

---

## Priorité 6 — Quantification GGUF (70B)

| Quant | Hypothèse |
| ----- | --------- |
| Q4_K_M | référence |
| Q4_K_S | un peu plus léger |
| IQ4_XS | autre 4 bits (shaders Vulkan ≠ forcément aussi rapides) |
| Q3_K_M | moins de bande passante |
| Q5_K_M | coût précision |

Comparer **PP + TG + qualité** (perplexité / récupération long ctx). Prioriser Q4_K_S et IQ4_XS avant Q3.

---

## Priorité 7 — Décodage spéculatif (TG, après Vulkan)

- Draft CPU : Llama 3.2 1B + `--spec-type draft-simple`, `--spec-draft-n-max` 3 puis 5
- Sans 2ᵉ modèle : `--spec-type ngram-simple` puis `ngram-mod`

Mesurer taux d’acceptation **et** TG net. N’améliore en général pas le PP.

---

## Priorité 8 — Fréquences mémoire / core GPU

Un facteur à la fois (sinon confondu) :

| Test | Modif |
| ---- | ----- |
| A | stock |
| B | mem +50 MHz |
| C | mem +100 MHz |
| D | core +50 MHz |
| E | core +100 MHz |

Suivre stabilité, températures, **tok/s par watt** (2 PSU).

---

## Plus tard — `--split-mode tensor`

Essai ponctuel avec `-fa on`. Contraintes : beaucoup plus de trafic PCIe ; KV quantifié souvent incompatible (F16 requis). Attendu : `layer` reste meilleur sur Polaris PCIe. Non prioritaire.

---

## Réserve — pistes complémentaires (hors liste 1–8)

Comparaison avec les axes déjà listés ci-dessus. **Ne pas** confondre avec un second balayage `-b`/`-ub`/threads.

| Piste | Statut vs ce plan | Intérêt | Difficulté |
| ----- | ----------------- | ------- | ---------- |
| **R1 — Profilage kernels Vulkan** | **Nouvelle** | Très élevé | Élevée |
| **R2 — Carte PCIe / sockets** | Déjà **priorité 4** (renforcée) | Élevé | Moyenne |
| **R3 — RAM / NUMA / préchargement** | Déjà **priorité 5** (étendue D/E) | Élevé (GPT-OSS) | Moyenne |
| **R4 — Buffers temporaires Vulkan** | **Nouvelle** (VRAM n’était vue qu’en masse) | Moyen → élevé | Élevée |
| **R5 — Routage experts MoE** | **Nouvelle** (≠ HOT_USES cache) | Élevé (GPT-OSS) | Élevée |

### R1 — Profilage réel des kernels Vulkan (priorité réserve #1)

Avant d’autres patches shaders : savoir ce que font les GPU **pendant** PP et TG.

| Question | Signal cherché |
| -------- | -------------- |
| Compute-bound vs memory-bound ? | timestamps GPU vs idle |
| Trous entre couches ? | gaps timeline |
| Temps morts CPU↔GPU / inter-GPU ? | sync / copies |
| Kernels mal occupés ? | durée vs workgroup |
| Sync 6 cartes coûteuse ? | barrières layer |

**Outils :** timestamps Vulkan côté backend (`ggml-vulkan`) — mesure GPU indépendante du wall-clock CPU ([docs.vulkan.org](https://docs.vulkan.org)).  
**Pas Radeon GPU Profiler :** matériel supporté ≥ RX 5000 — **RX 570/580 exclus**.

Hypothèse : instrumenter TheTom / llama.cpp Vulkan révèle des pertes invisibles dans `benchmark_polaris.ps1` (tok/s seuls).

### R4 — Mémoire temporaire Vulkan (poids · KV · scratch)

Sur 8 Go/carte, les 8 Go ne sont pas tous pour les poids. Séparer :

1. VRAM **poids**
2. VRAM **KV**
3. VRAM **buffers temporaires / compute** (surtout PP)

Hypothèse : scratch surdimensionné au préremplissage → marge pour **↑ ctx** (cible 25,6k 70B) sans ↓ débit. Mesurer allocs / pics avant de toucher aux shaders.

### R5 — Routage MoE (campagne B, sans réactiver le cache)

Complément à [Plan Optimiser MoE.md](Plan%20Optimiser%20MoE.md) : HOT_USES = politique **cache** (déjà non retenue). Ici = **comportement du routeur** pour juger le placement **statique** S-23.

| Mesure | Usage |
| ------ | ----- |
| Fréquence par expert | hot vs cold |
| Experts les plus sollicités | candidats GPU / préchargement |
| Changement d’experts token→token | coût transferts |
| Transferts CPU réellement nécessaires | goulot DRAM |

Ne **pas** réactiver `--moe-cache` tant que la cause de la régression ~9× n’est pas comprise (déjà documentée : thrash staging).

### À ne pas faire pour l’instant

- Dizaines de combos `-t`/`-tb` à l’aveugle (sweep partiel déjà fait / à faire **ciblé** seulement).
- Multiplier les quants **sans** bench qualité.
- ↑ fréquences GPU **sans** connaître le goulot (attendre R1 ou un signal mémoire clair).
- Forcer `--split-mode tensor` sans preuve compatibilité + bénéfice.
- Empiler des mods Vulkan sans effet **individuel** mesuré (protocole labo).

---

## Campagnes de mesure

### Campagne A — Llama 3.3 70B

- PP : ctx prompt 4k / 8k / 16k / 25,6k
- TG : contexte déjà rempli, **128** tokens générés
- Axes : Vulkan GCN → batchs → tensor-split → ordre GPU → quants
- Réserve : **R1** profilage → **R4** temporaires (surtout ctx 25,6k)

### Campagne B — GPT-OSS 120B

- Réf. figée : S-23, `-t 8`, `--moe-cache off`
- Axes : NUMA / RAM / préchargement ; Vulkan GCN **à part**
- Réserve : **R5** routage experts (logs, pas cache)

Ne pas mélanger les CSV des deux campagnes.

---

## Livrables dépôt

| Élément | Rôle |
| ------- | ---- |
| `patches/gcn-fa-lds.patch` | build A |
| `patches/gcn-mmq-proprietary.patch` | build B |
| `patches/gcn-fa-mmq-combined.patch` | build A+B |
| `scripts/appliquer_patch_gcn.ps1` | appliquer / vérifier |
| `scripts/benchmark_polaris.ps1` | PP/TG, warm-up, ≥5 runs, CSV, métadonnées build |
| `scripts/lancer_70b_6gpu.ps1` | `-Batch`, `-UBatch`, `-Threads`, `-ThreadsBatch`, `-TensorSplit` |

---

## Hiérarchie de travail

| # | Expérience | Objectif | Statut |
| - | ---------- | -------- | ------ |
| 1 | Patch Vulkan GCN (4 builds) | PP | **Fait** — MMQ |
| 2 | `-b` / `-ub` | PP | **Fait** — `1024:256` |
| 3 | `--tensor-split` | équilibre GPU / VRAM | **Fait** — `0.75` sur V0 |
| 4 | Carte PCIe + ordre `--device` | transferts | **Fait** — 570/PCH en dernier |
| 5 | NUMA A/B/C (GPT-OSS) | experts CPU | **Fait** — sans `--numa` ; D/E optionnels |
| 6 | Quants GGUF | TG + VRAM + qualité | à faire |
| 7 | Spéculation | TG | à faire |
| 8 | Fréquences GPU | bande passante | à faire **après** goulot connu |
| R1 | Profilage timestamps Vulkan | diagnostic | réserve |
| R4 | Buffers temporaires Vulkan | VRAM / ctx | réserve |
| R5 | Routage MoE (sans cache) | placement | réserve |

**Verdict opérationnel :**
- **70B :** `builds/mmq` + `-b 1024 -ub 256` + `--device Vulkan1,…,Vulkan5,Vulkan0` · sans tensor-split · sans `-tb`.
- **GPT-OSS :** S-23 + `-t 8` + `--moe-cache off` · **sans `--numa`**.
- Suite : priorité **6** (quants) / **D–E** optionnels / réserve **R1**.
