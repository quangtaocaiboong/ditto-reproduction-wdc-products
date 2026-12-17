# Stage 2 — Methodology

**Status:** Frozen design, conditional on two gates (see `experiment_protocol.md` §0): **G1**, the dataset audit, and **G2**, the 2023–2026 novelty search. Their outcomes can change only the parts marked *[gate-dependent]*, and only according to the decision rules written in advance.

Facts taken from the literature are marked **[V]** when verified against the full text (see `literature_review.md`). Everything else here is a design decision, not a finding.

---

## 1. Task formulation

Each **offer** is a record from a web shop:

$$x = (\text{title}, \text{description}, \text{brand}, \text{price}, \text{priceCurrency})$$

These are the five attributes of WDC Products [V]. In training data every offer also carries a **cluster ID** $c(x)$ naming the real-world product it describes.

- **Pair-wise matching:** given $(x_a, x_b)$, predict $y = \mathbb{1}[c(x_a) = c(x_b)]$.
- **Retrieval (catalog deduplication):** given a query offer and a catalog, rank the catalog so that offers of the same product come first.

**Design consequence.** The model is a **bi-encoder**: each offer is encoded once into a vector, and pairs are scored from those vectors. This allows retrieval and fast inference. Its known weakness is generalizing to unseen products: R-SupCon's precision falls from 76.18 to 41.73 on unseen products (80% corner cases, medium development set, WDC Products Table 4 [V]). Fixing that weakness is the target.

## 2. Input serialization

**Semantic view.** Ditto-style serialization:

$$s(x) = \texttt{[COL] title [VAL]}\ t\ \texttt{[COL] brand [VAL]}\ b\ \texttt{[COL] description [VAL]}\ d_{\le 64}$$

where $d_{\le 64}$ is the description cut to its first 64 word-piece tokens, and the whole input is capped at 128 tokens.

- **Price and currency are left out of every model's input.** The same product sells at different prices in different shops, so price is a spurious cue for identity across sources. Every model we train uses the same serialization, so the comparison stays fair.
- **Published numbers are not affected.** Published baselines may serialize differently. We quote their numbers only as reference points.

## 3. Attribute extraction *[gate-dependent: the attribute set]*

$E(x)$ maps an offer to sets of normalized values $V_k(x)$, one set per attribute type $k \in K$. A set may be empty, which means the attribute is **missing**. LLMs are not used, per the project rules.

| $k$ | Source and rule (title first, then description) | Normalization |
|---|---|---|
| brand | the `brand` field if present; otherwise a match against a lexicon built from the brand fields of **training** offers | lowercase; alias table (e.g., "hewlett packard" → "hp") |
| model | tokens that mix letters and digits, ≥ 3 characters, excluding a stop-list (`5g`, `4k`, `1080p`, `ddr4`, unit-like tokens, …) | lowercase; remove `-`, `/` and spaces |
| capacity | number + {MB, GB, TB}, including variants such as `256G` and `1 TB` | converted to GB as a canonical number |
| size | number + {inch, ", cm, mm} | converted to cm, rounded to 0.5 |
| color | closed lexicon of about 40 colour words, with a synonym table (grey/gray, schwarz/black, …) | canonical English name |

**Relation between two offers, per attribute $k$:**

$$
r_k(a,b) =
\begin{cases}
\text{agree} & V_k(a) \neq \emptyset,\ V_k(b) \neq \emptyset,\ V_k(a) \cap V_k(b) \neq \emptyset \\
\text{conflict} & V_k(a) \neq \emptyset,\ V_k(b) \neq \emptyset,\ V_k(a) \cap V_k(b) = \emptyset \\
\text{missing} & \text{otherwise}
\end{cases}
$$

**Why the definition uses set overlap, not equality.** Titles often hold several values of one type, e.g. "8GB RAM 256GB". With equality, such cases would produce false conflicts. With overlap, two offers conflict only when they share no value at all. The cost is that some real conflicts are missed, which we accept: a false conflict would train the model to push apart offers that may be identical.

**Critical attributes:** $K_c = \{\text{model}, \text{capacity}, \text{size}, \text{color}\}$. Brand is used as a constraint during mining (§6) and also counts as a conflict when both brands are known and differ. The **conflict count** is

$$\kappa(a,b) = \sum_{k \in K_c \cup \{\text{brand}\}} \mathbb{1}[r_k(a,b) = \text{conflict}]$$

**Extractor quality.** Precision and recall per attribute are measured on two sets: about 150 hand-labeled WDC Products **training** offers (in-domain), and the WDC-PAVE gold annotations (out-of-domain) [V]. These numbers are reported in the paper; extractor quality is never assumed.

## 4. Encoder and attribute view

**Encoder.** `roberta-base`, as in R-SupCon [V], so the comparison isolates the effect of training. It is fine-tuned, never trained from scratch, and uses mean pooling over the last hidden layer:

$$h_{\text{sem}}(x) = \text{MeanPool}\big(f_\theta(s(x))\big) \in \mathbb{R}^{d}, \quad d = 768$$

**Attribute view.** The extracted attributes are serialized as text, with explicit markers for missing values:

$$s_{\text{att}}(x) = \texttt{[BRAND]}\ v_{\text{brand}}\ \texttt{[MODEL]}\ v_{\text{model}}\ \texttt{[CAP]}\ v_{\text{cap}}\ \texttt{[SIZE]}\ v_{\text{size}}\ \texttt{[COLOR]}\ v_{\text{color}}$$

Each $v$ is the value set joined into one string, or `none`. The input is capped at 48 tokens. The **same encoder** $f_\theta$ (shared weights) encodes it:

$$h_{\text{att}}(x) = \text{MeanPool}\big(f_\theta(s_{\text{att}}(x))\big)$$

**Why encode attributes as text with the shared encoder, rather than with learned embeddings per value:** unseen products bring **unseen attribute values**, such as new model numbers. A lookup table of value embeddings cannot represent them. Subword encoding through a pretrained encoder can. The design follows directly from the unseen-entity goal, and it adds no parameters.

## 5. Fusion

**Main design: gated fusion.**

$$g = \sigma\big(W_g [h_{\text{sem}}; h_{\text{att}}] + b_g\big) \in (0,1)^d$$
$$h = g \odot h_{\text{sem}} + (1-g) \odot W_a h_{\text{att}}$$

with $W_g \in \mathbb{R}^{d \times 2d}$ and $W_a \in \mathbb{R}^{d \times d}$.

**Projection for the contrastive loss** (following SupCon [V]: the loss acts on normalized projector outputs):

$$z = \frac{p(h)}{\lVert p(h) \rVert_2}, \qquad p(h) = W_2\, \text{ReLU}(W_1 h), \quad W_1 \in \mathbb{R}^{d \times d},\ W_2 \in \mathbb{R}^{128 \times d}$$

**Variants:**

| Variant | $h$ | Role |
|---|---|---|
| semantic-only | $h = h_{\text{sem}}$ | baseline for H1 |
| concatenation + projection | $h = W_c [h_{\text{sem}}; h_{\text{att}}]$ | fusion ablation |
| **gated** | as above | **main** |

**Why gating.** Many offers have few attributes, so the attribute view is often mostly `none`. A per-dimension gate can learn to rely on the semantic view in exactly those cases, which plain concatenation cannot do as directly.

**Why no attention-based fusion.** Here there are only two vectors to combine. Attention over two items reduces to a learned weighted sum, which is essentially gating. It is not run unless compute is left over.

## 6. Contrastive objective with mined negatives

### 6.1 Batch construction

All offers used here come from the **training** split only.

1. Sample $M$ clusters that have at least two training offers.
2. From each, sample 2 offers: an **anchor** and a **positive**.
3. For each anchor $i$, add one **mined negative** $n_i$ (§7).
4. The batch $B$ then holds $3M$ items, each labeled with its own cluster ID.

A mined negative whose cluster happens to be in the batch already simply joins it as a positive of that cluster, so the labels stay consistent.

### 6.2 Supervised contrastive loss

This is SupCon [V]. Let $I \subseteq B$ be the items that have at least one positive in the batch, $P(i) = \{p \in B \setminus \{i\} : c(p) = c(i)\}$, and $A(i) = B \setminus \{i\}$:

$$\mathcal{L}_{\text{sup}} = \frac{1}{|I|} \sum_{i \in I} \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{a \in A(i)} \exp(z_i \cdot z_a / \tau)}$$

- $z \cdot z'$ is cosine similarity, since the vectors are normalized.
- $\tau = 0.07$, as in R-SupCon [V].
- Each mined negative enters the denominator of **every** anchor in the batch, not only its own. This is the same mechanism as SimCSE's hard-negative term [V], extended to several positives per anchor.

### 6.3 Attribute-aware margin term (optional; tested by ablation)

Let $C = \{(i,j) \in B^2 : c(i) \neq c(j),\ \kappa(i,j) \ge 1\}$ be the pairs in the batch from different clusters with at least one attribute conflict:

$$\mathcal{L}_{\text{att}} = \frac{1}{|C|} \sum_{(i,j) \in C} \max\big(0,\ z_i \cdot z_j - m\big), \qquad m = 0.5$$

$$\mathcal{L} = \mathcal{L}_{\text{sup}} + \lambda\, \mathcal{L}_{\text{att}}, \qquad \lambda \in \{0, 0.1, 0.5\}\ \text{(chosen on validation)}$$

If validation picks $\lambda = 0$, we report that the margin term did not help. The term is not kept for the sake of novelty.

### 6.4 Effective batch size

R-SupCon uses 1024 [V]. A free Colab T4 cannot fit that with RoBERTa-base at 128 tokens.

- **Main choice:** gradient caching (GradCache) with an effective batch of $3M = 510$ ($M = 170$) and chunks of 32–64. Citation still to be verified before use.
- **Fallback:** a plain batch of $3M = 192$.
- **Hard rule:** every contrastive model uses the **same** effective batch, including the R-SupCon reimplementation. The difference from 1024 is reported as a protocol deviation.

## 7. Negative mining arms

**Candidate pool.** For an anchor $i$, the candidates are all training offers $j$ with $c(j) \neq c(i)$. Validation and test offers are never in the pool.

**Similarity used for mining.** The cosine of character TF-IDF vectors (3–5-grams, fitted on training titles), computed once. Let $T_i$ be the $K = 50$ most similar candidates.

The similarity is kept **static** on purpose: all arms then share the same candidates, and the only thing that varies is the selection rule. Refreshing the pool from the model's own embeddings (as in ANCE) is a possible extension, not part of the main design.

**False-negative guard** $G$. A candidate $j$ is removed from $T_i$ if all of the following hold:

- $\text{sim}(i,j) \ge 0.9$;
- $\kappa(i,j) = 0$;
- at least 2 attributes in $K_c \cup \{\text{brand}\}$ agree.

Such pairs are probably duplicates that ended up in different clusters (label noise). This is the RocketQA idea [V], with interpretable attribute agreement in place of a cross-encoder filter. Every removal is logged, and 100 removed pairs are checked by hand.

**The three arms**, re-sampled every epoch:

| Arm | Rule for $n_i$ |
|---|---|
| **R** (random) | uniform over all candidates |
| **S** (similarity-hard) | uniform over $T_i \setminus G$. This stands for current practice: Sudowoodo's TF-IDF k-means within-cluster negatives [V], DPR's BM25 negatives, WDC Products' title-similarity corner cases [V] |
| **A** (attribute-conflict-hard) | from $T_i^{A} = \{ j \in T_i \setminus G : \kappa(i,j) \ge 1 \}$. If both brands are known, prefer candidates with the same brand, i.e. the same product line in a different variant. If $T_i^{A} = \emptyset$, fall back to the S rule; the fallback rate is logged |

**Similarity matching between S and A.** A could look better only because its negatives are simply harder (more similar). To rule that out:

1. Sample A's negatives for the epoch first.
2. Bin their similarities into deciles, giving a histogram $\pi^{A}$.
3. Sample S's negatives with weights per bin so that their similarity distribution matches $\pi^{A}$.

After this, S and A differ only in whether the negative conflicts on an attribute. We also report how many of S's negatives happen to have a conflict anyway. Because S is drawn by similarity alone, it naturally contains some; that number shows how much targeting A adds over chance.

## 8. Matching decision

Two ways to decide; the choice is made on validation F1.

1. **Cosine threshold:** predict MATCH if $z_a \cdot z_b \ge \theta$, with $\theta$ tuned on validation.
2. **Light head with a frozen encoder.** R-SupCon [V] found freezing the encoder better than further updating it. The head is an MLP on

$$\phi(a,b) = \big[u,\ v,\ |u-v|,\ u \odot v,\ \rho(a,b)\big]$$

   - $u = h(x_a)$ and $v = h(x_b)$ are the representations *before* projection; the first four terms are R-SupCon's pair input [V].
   - $\rho(a,b) \in \{0,1\}^{3|K|}$ is a one-hot vector of agree / conflict / missing for each attribute.
   - The MLP has one hidden layer of 256 units, is trained with BCE on the training pairs, and its threshold is tuned on validation.

The $\rho$ features reach the head directly, so they could be credited wrongly to the *representation*. Ablations therefore include **"R-SupCon + $\rho$ in the head"** and **"ACEM − $\rho$"**.

**Retrieval mode.** Rank catalog offers by $z_q \cdot z_c$ for Recall@K. The demo first retrieves the top-K by cosine, then scores those candidates with the head.

## 9. Full ACEM configuration

Gated fusion + arm A + guard $G$ + $\mathcal{L}_{\text{att}}$ (with $\lambda$ chosen on validation) + the head with $\rho$ (if validation prefers the head over the cosine threshold).

## 10. Notation

| Symbol | Meaning |
|---|---|
| $c(x)$ | cluster (product) ID of offer $x$ |
| $V_k(x)$ | normalized value set of attribute $k$ |
| $r_k$, $\kappa$ | relation per attribute; number of conflicts |
| $h_{\text{sem}}, h_{\text{att}}, h$ | semantic, attribute and fused representations ($\mathbb{R}^{768}$) |
| $z$ | normalized projection ($\mathbb{R}^{128}$) |
| $\tau, m, \lambda$ | temperature, margin, weight of $\mathcal{L}_{\text{att}}$ |
| $T_i$, $G$ | top-K candidate pool; false-negative guard |
| R / S / A | random / similarity-hard / attribute-conflict-hard arms |
