# Latent Connectivity Detection using the Temporal Dimension

### Detecting Coordinated Influence Campaigns from Activity Timing Alone

Not all connections between individuals are apparent in the structural network data we have access to. Coordinated actors — such as the accounts behind a state-backed influence operation — often have no explicit links between them: they do not follow, mention, or reply to one another, and they may even operate across separate platforms. Yet they are connected in a latent sense, driven by a shared operator, schedule, or automation.

In this demo, we show that such hidden communities can be recovered using **nothing but the timing of their activity**. We introduce the notion of a user's **temporal fingerprint**, defined by the gaps between their consecutive actions (the inter-event time distribution), and find that members of the same community exhibit strikingly similar fingerprints.

Because this methodology relies *only* on the temporal metadata of activity — no network structure, no user-generated content — it can be applied to virtually any temporal dataset, including encrypted or content-redacted domains where only timestamps are available.

We demonstrate the approach on a dataset of **state-backed information operations on Twitter (X)**, which bundles together four distinct influence campaigns attributed to different countries of origin. These campaign labels serve as ground-truth communities, letting us quantify how well a purely temporal method recovers them.

**Overview**
1. **Loading the data** — posting metadata from four Twitter influence campaigns
2. **Preprocessing (Building the Connections)** — computing each user's temporal fingerprint and the pairwise similarity between users
3. **Analysis & Visualization** — detecting communities via graph clustering and inspecting their temporal signatures
4. **Evaluation & Benchmarking** — scoring the recovered communities against ground truth, and comparing against a time-series foundation model (Amazon's Chronos)

**Method in brief**

We characterize each user by their *silence periods* — the time elapsed between consecutive posts — and measure the similarity between any two users as the **Kolmogorov–Smirnov distance** between their silence-period distributions. These similarities form a weighted graph, on which we run **Louvain** community detection to surface the latent communities. We evaluate the result against the ground-truth campaign labels using **Normalized Mutual Information (NMI)**, and benchmark it against communities derived from a pretrained time-series foundation model (Chronos).

**Files**
- `data/Twitter_multiple_campigns/demo.csv`: raw posting metadata (one row per tweet)

**Additional demos**
- `demo/demo_prediction.ipynb`: prediction of community members at subsequent timestamps (`data/Ethereum_prediction/`)
- `demo/demo_cross_domain.ipynb`: coordination detection across domains (`data/Ethereum_cross_market/`)
- `demo/demo_generative_model.ipynb`: the generative model reproducing the temporal signature of coordination

**Requirements**

Install the packages with `pip install -r requirements.txt`, and run each notebook from the `demo/` folder (the notebooks read the data from `../data/`). The Chronos baseline in `demo/demo_communities_new.ipynb` additionally requires `torch` and `chronos-forecasting`.

**Citation**

If you find our work useful, please kindly consider citing the original paper: https://arxiv.org/pdf/2407.04350

```python
from itertools import combinations
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import normalized_mutual_info_score
from tqdm import tqdm
from typing import Tuple, List, Set
```

### Loading the data: Twitter (X) influence campaigns

The dataset consists of tweets from **state-backed information operations on Twitter (X)**, collected over the span of one month (March 2018). It bundles together **four separate influence campaigns**, each attributed to a different country of origin, which gives us a natural set of ground-truth communities to detect. The schema:
- `tweet_id` (int): unique identifier of the tweet
- `user_id` (string): identifier of the account that authored the tweet (anonymized as a hash for most accounts)
- `tweet_time` (string): the date and time at which the tweet was posted, in the format `%Y-%m-%d %H:%M:%S`
- `year_month` (string): the year and month of the tweet (e.g., `2018-03`)
- `label` (string): the influence campaign the account belongs to, named by its country of origin

In total, the dataset contains **58,043 tweets** from **518 unique accounts**. The accounts and posts break down across the four campaigns as follows:

| Campaign (`label`) | Accounts | Tweets |
| --- | ---: | ---: |
| Egypt | 101 | 35,330 |
| Iran | 89 | 16,170 |
| Honduras | 178 | 4,634 |
| Equador | 150 | 1,909 |

*Note: all accounts in this demo originate from a single platform (Twitter), so the domain dimension is not used here. A 'user' is therefore identified solely by `user_id`.*

```python
# Constants
TIME_COL = "tweet_time"
USER_COL = "user_id"
LABEL_COL = "label"

demo_df = pd.read_csv("../data/Twitter_multiple_campigns/demo.csv", index_col=0, parse_dates=["tweet_time"])
demo_df.sample(5)
```

```
                 tweet_id                                       user_id          tweet_time year_month     label
51750  975160039353798656  Mq0gFd4vNQsuFWxV6ahs6bh5ntPccrzYghik5teITZA= 2018-03-18 00:00:00    2018-03   Equador
52841  973922171734188032   HJ61456sIPybGpyx9E6CUXMra7ToyhVCcnZeBJqlbw= 2018-03-14 14:01:00    2018-03   Equador
23302  970619237671882752  QslSzHzmHcaM1LV7gCZUiDRyE4ZDDV4MgYfY35jiSPA= 2018-03-05 11:17:00    2018-03     Egypt
25734  979082693018300416  JclJ1O9wZjJpSyaUlx9f33GQvAUsnRfQGy3exr37HBw= 2018-03-28 19:47:00    2018-03     Egypt
54782  977569980551254016  YQHivFGpg2YQ6J4juCzmPm8tEwb8m8uEUmC0FjeIwfI= 2018-03-24 15:37:00    2018-03  Honduras
```

### Preprocessing (Building the Connections)

To extract communities from the data, we'll first need to establish and evaluate the relationship between each pair of users.

This step will include:
1. Computing the *silence periods* between users' consecutive activities, as well as another benchmark representation of their activity
2. Grouping all the information per user
3. Filtering based on minimum activity
4. Computing the KS distance between the silence periods vectors of every pair of users

#### Computing Silence Periods

A silence period is the period of time that elapsed between two consecutive events. In our case, we will define it as the time, in seconds, between two consecutive posts by the same user.

*(Note: Since we later plot the silence period distributions on a log-log scale, we add a precautionary 1 second to all silence periods to avoid a log(0) value)*

```python
# Compute the silence periods per user
# Important: If cross-domain, sort by ["user", "domain", "time"]
demo_df = demo_df.sort_values([USER_COL, TIME_COL]).reset_index(drop=True)
demo_df['silence_period'] = demo_df.groupby([USER_COL])[TIME_COL].diff().dt.total_seconds().add(1)
demo_df.head()
```

```
             tweet_id                                       user_id          tweet_time year_month  label  silence_period
0  970676693336756224  +++b8OEhN1AawJWWWhVA4Yjhtzj2izkITEF2G47vARE= 2018-03-05 15:05:00    2018-03  Egypt             NaN
1  978241543067848704  +++b8OEhN1AawJWWWhVA4Yjhtzj2izkITEF2G47vARE= 2018-03-26 12:05:00    2018-03  Egypt       1803601.0
2  978241876280168448  +++b8OEhN1AawJWWWhVA4Yjhtzj2izkITEF2G47vARE= 2018-03-26 12:06:00    2018-03  Egypt            61.0
3  978247565245386752  +++b8OEhN1AawJWWWhVA4Yjhtzj2izkITEF2G47vARE= 2018-03-26 12:29:00    2018-03  Egypt          1381.0
4  978248363324960768  +++b8OEhN1AawJWWWhVA4Yjhtzj2izkITEF2G47vARE= 2018-03-26 12:32:00    2018-03  Egypt           181.0
```

We also keep a benchmark representation of each post's creation time, expressed numerically as the number of seconds since the earliest post in the cohort. This is the representation later consumed by the Chronos foundation model.

```python
# We'll use as a benchmark a numeric representation of the creation time of the post,
# relative to the earliest posting time in the cohort
min_time = demo_df[TIME_COL].min()
demo_df["time_from_start"] = (demo_df[TIME_COL] - min_time).dt.total_seconds()
demo_df.head()
```

Next, we collect all the per-user information into a single row per user: their posting times, their silence periods, their `time_from_start` sequence, and their ground-truth campaign label.

```python
# Aggregate information per user.
from pandas.core.groupby import DataFrameGroupBy

def agg_per_user(user_data: DataFrameGroupBy) -> pd.Series:
	"""Aggregates information per user"""
	creation_times = user_data[TIME_COL].tolist()
	silence_periods = user_data["silence_period"].dropna().tolist()
	time_from_start = user_data["time_from_start"].tolist()
	labels = user_data["label"].tolist()[0]
	return pd.Series([creation_times, silence_periods, time_from_start, labels])

grouped_df = demo_df.groupby([USER_COL]).apply(agg_per_user)
grouped_df.columns = ["creation_times", "silence_periods", "time_from_start", "label"]
grouped_df.head()
```

Finally, we filter out accounts with too little activity, since a meaningful temporal fingerprint requires a sufficient number of (distinct) silence periods.

```python
# Filter users based on minimum activity
MINIMUM_ACTIVITY = 20
MINIMUM_UNIQUE_ACTIVITY = 10
users_before = len(grouped_df)
grouped_df = grouped_df[grouped_df["creation_times"].apply(len) >= MINIMUM_ACTIVITY]
grouped_df = grouped_df[grouped_df["silence_periods"].apply(lambda sp: len(set(sp))) >= MINIMUM_UNIQUE_ACTIVITY]
print(f"Number of users after filtering: {users_before} -> {len(grouped_df)}")
```

```
Number of users after filtering: 518 -> 246
```

#### Computing the KS (Kolmogorov–Smirnov) distance

The [Kolmogorov–Smirnov test](https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Smirnov_test) is a nonparametric test for determining whether two samples of data came from the same distribution, or in other words, the likelihood of observing the two samples of data given that they were drawn from the same probability distribution.

The outcome (statistic) of the test is the maximum distance per value observed between the two provided empirical distributions:

<img src="demo/demo_v2_files/ks-statistic-illustration.png" alt="KS statistic illustration" style="width: 200px;"/>

We will employ this test to evaluate the similarity between the inter-event time distributions of every pair of users, where lower KS values indicate closer distributions. Our hypothesis is that community members will have similar inter-event time distributions.

*Note: for large datasets, we recommend using a parallelized framework like Spark instead of pandas*

```python
def compute_pairwise_ks(grouped_df: pd.DataFrame):
	"""
	Compute the KS distance for every unique pair of users
	(skipping symmetrical and self-comparisons).
	"""
	N = len(grouped_df)
	indices_pairs = list(combinations(range(N), 2))
	ks_results = []
	for i, j in tqdm(indices_pairs, desc="computing pairwise ks distance..."):
		user1 = grouped_df.iloc[i]
		user2 = grouped_df.iloc[j]
		sp1 = user1.silence_periods
		sp2 = user2.silence_periods
		ks, p_val = ks_2samp(sp1, sp2)
		ks_results.append((user1.name, user1.label, user2.name, user2.label, float(ks), float(p_val)))

	ks_results = pd.DataFrame(
		ks_results,
		columns=["user_1", "user_1_label", "user_2", "user_2_label", "ks_dist", "p_val"]
	)
	return ks_results

ks_results = compute_pairwise_ks(grouped_df)
ks_results.sort_values('ks_dist').head(5)
```

```
                                             user_1 user_1_label                                       user_2 user_2_label   ks_dist  p_val
19904  Jfgqn4VEUT+ACrlMhNvrlEuIyGti1ecg2WdYTsQwN04=      Equador     aLNV3qn9lGjJHBWeAEHGhWN3t4krOfldep2aKmWM=      Equador  0.000000    1.0
10320   7ZSM4k21frzmkDROqCS38imaXFhJhGQIIf37G13ANI=      Equador  TVxzKY9NqIuznc6b9oG7Afg4F0XdtgmNLeJvoqfLRF0=      Equador  0.000000    1.0
14249     9YDoUrbMYf40iztO5BeGRNVlkNAM5JTOfoMi1Bog=         Iran   L05GX6+JZYrHj4DE8dQ7HWzOC0L4ad+Q3f++jENS5g=         Iran  0.006828    1.0
16524  E0ScPMrZ2yis7FTihIkAzGzV2ptapLtZPXFiMYRB0Qo=        Egypt  aBYabn8qk9Xa+hYPdDW3Mu2mZwge7y7Hw9xftZwkY8g=        Egypt  0.008217    1.0
11420                            826307012162101248         Iran                            906031636264787969         Iran  0.008293    1.0
```

The most similar pairs already belong to the same campaign — an encouraging sign that the temporal fingerprint carries community signal.

### Analysis & Evaluation

Now that we have computed the KS-distance for every pair of users, we will use it to determine communities among users.

Edge weight: we define the edge weight as the bursty similarity between the two users, `1 - ks`, so that users with closer inter-event time distributions are connected by stronger edges. We then build a weighted graph (users as nodes, transformed KS as edge weights) and run the **Louvain** algorithm to extract communities.

```python
ks_results["weight"] = 1 - ks_results["ks_dist"]

G_similarity = nx.from_pandas_edgelist(ks_results, source='user_1', target='user_2', edge_attr="weight")

ks_communities = nx.community.louvain_communities(G_similarity, resolution=1)
```

For evaluation, we extract the ground-truth communities directly from the campaign labels.

```python
# extract true communities from the labels
true_communities = grouped_df.reset_index().groupby(LABEL_COL)[USER_COL].agg(set).to_list()
```

### Visualizations of Results

We plot the cumulative distribution function (CDF) of the silence periods of the 10 most central users of two detected communities (the users with the smallest mean KS distance to the other members of their community), colored by community. Members of the same community trace out near-identical curves, visually confirming that a shared temporal fingerprint underlies the latent connection.

```python
def plot_cdf_with_color(data, ax, color, label, marker="*"):
    sorted_data = np.sort(data)
    cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    ax.step(sorted_data, cdf, color=color, marker=marker, markersize=5, alpha=0.5, label=label)
    ax.set_title("Cumulative Distribution Functions, Colored by Community")
    ax.legend(bbox_to_anchor=(1, 0.75))

def plot_communities(*communities, activity_df: pd.DataFrame):
    colors = plt.cm.rainbow(np.linspace(0, 1, len(communities)))
    fig1, ax1 = plt.subplots(1, 1, figsize=(10, 6))
    for community, color in zip(communities, colors):
        for user in community:
            data = activity_df.loc[user]["silence_periods"]
            plot_cdf_with_color(data, ax1, label=user, color=color)
    ax1.set_xscale("log")

def get_most_central_users(community, ks_results, num_users=10):
    """
    Return the users with the smallest mean KS distance to the other members of their community.
    """
    mean_distance = {}
    for user in community:
        user_pairs = ks_results[(ks_results["user_1"] == user) | (ks_results["user_2"] == user)]
        user_pairs = user_pairs[user_pairs["user_1"].isin(community) & user_pairs["user_2"].isin(community)]
        mean_distance[user] = user_pairs["ks_dist"].mean()
    return sorted(mean_distance, key=mean_distance.get)[:num_users]

# To keep the figure readable, we plot the 10 most central users of each community
central_users_1 = get_most_central_users(ks_communities[0], ks_results)
central_users_2 = get_most_central_users(ks_communities[1], ks_results)
plot_communities(central_users_1, central_users_2, activity_df=grouped_df)
```

![CDFs colored by community](demo/demo_v2_files/plot_two_communities.png)

### Evaluation

Let's compare the clustering of our method to the ground truth.

It is important to note that due to the filtering of weak ties and the edge-selection process of Louvain, it is very possible that some users in the raw dataset will not appear in any community. Therefore, in evaluating our results, we will only look at users that *do* appear in a community.

The ground truth here is simply the campaign each account belongs to (the `label` column: Egypt, Iran, Honduras, or Equador). As our accuracy metric, we use [Normalized Mutual Information](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.normalized_mutual_info_score.html), a well-known standard metric for clustering tasks.

```python
# Evaluate the accuracy of the predicted communities by computing the Normalized Mutual Information score

def map_community_sets_to_labels(communities: List[Set], all_users: List[Tuple | str]) -> List[int]:
	"""
	Convert a list of communities into a vectorized form of: [1, 1, 2, 2, 3, 3, 3, ...]
	* Note: the labels assigned to communities here do not necessarily match the labels in the dataframe.
	"""
	user_to_label = {user_id: -1 for user_id in all_users}
	for community_id, community in enumerate(communities):
		for user in community:
			user_to_label[user] = community_id
	return [user_to_label[user_id] for user_id in all_users]


def compute_nmi(predicted_communities: List[Set], true_communities: List[Set]) -> float:
	"""Compute the Normalized Mutual Information score of two clusterings."""
	all_users = list(set.union(*true_communities))
	predicted_labels = map_community_sets_to_labels(predicted_communities, all_users)
	true_labels = map_community_sets_to_labels(true_communities, all_users)
	return normalized_mutual_info_score(true_labels, predicted_labels)

nmi = compute_nmi(predicted_communities=ks_communities, true_communities=true_communities)
print(f"KS NMI score: {nmi}")
```

```
KS NMI score: 0.5685371445799178
```

### Benchmarking: Time-series Foundation Models

To put our method in context, we compare it against a strong, modern baseline built on a **time-series foundation model**. Where our approach is a lightweight, fully statistical one (the KS distance between inter-event time distributions), this benchmark represents the deep-learning alternative: let a large pretrained neural network learn a representation of each user's activity, and cluster on top of that.

#### About Chronos

[**Chronos**](https://github.com/amazon-science/chronos-forecasting) is a family of pretrained time-series forecasting models developed by **Amazon Science** ([Ansari et al., 2024](https://arxiv.org/abs/2403.07815)). Its key idea is to treat forecasting as a *language modeling* problem: a continuous time series is scaled and **quantized into a fixed vocabulary of discrete tokens**, and a standard transformer language model — Chronos is built on Google's **T5** encoder-decoder architecture — is then trained over these tokens. The models are pretrained on a large corpus of real and synthetic time series, which lets them generalize to **unseen series in a zero-shot fashion**, without any task-specific training.

We use the `amazon/chronos-t5-base` checkpoint — a **200M-parameter** model — which has a context window (`MODEL_CONTEXT_LENGTH`) of 512 tokens and produces 768-dimensional hidden states.

#### Why Chronos for this task

- **Same minimal inputs.** Like our method, Chronos consumes *only* the temporal signal — no text, no network structure — so the comparison stays within our "temporal metadata only" premise.
- **Zero-shot, no labels.** As a pretrained foundation model it requires no fine-tuning or labeled training data, matching the unsupervised nature of the problem.
- **A meaningful upper-bar.** It is a representative, state-of-the-art way to embed activity sequences, telling us whether the simple statistical fingerprint is competitive with a heavyweight learned representation.

Note that we do **not** use Chronos to forecast. Instead we use its encoder as a **feature extractor**: we pass each user's activity sequence through the model and read out the resulting contextual embeddings.

#### Step-by-step process

1. **Load the model** onto the available device (CUDA / MPS / CPU) and fix a random seed for reproducibility.
2. **Build per-user input sequences** from `time_from_start` (each user's posting timeline, in seconds since the cohort's first post). Each sequence is **truncated** to the model's 512-token context length and **left-padded** with zeros so all sequences share the same length (as per the authors' instructions).
3. **Extract embeddings.** Running in batches and in evaluation mode, we feed the sequences through Chronos' encoder and **mean-pool** the per-timestep hidden states into a single 768-dimensional vector per user.
4. **Compute pairwise similarity.** We take the **cosine similarity** between every pair of user embeddings, yielding a similarity matrix that plays the same role as the KS-based weights did earlier.
5. **Detect communities** with Louvain on the resulting graph, exactly as before.
6. **Evaluate** the communities against the campaign labels with NMI, on an identical footing.

```python
import seaborn as sns
import torch
import torch.nn.functional as F

from chronos import ChronosPipeline
from sklearn.metrics.pairwise import cosine_similarity
```

```python
CUDA = torch.device('cuda:0')
MPS = torch.device('mps')

device = CUDA if torch.cuda.is_available() else MPS if torch.backends.mps.is_available() else "cpu"
print(f"Available device: {device}")

# Set the seed for all random number generators on all devices
SEED = 13
torch.manual_seed(SEED)
np.random.seed(SEED)
```

```python
# load chronos
print(f"loading model to device: {device}...")
chronos = ChronosPipeline.from_pretrained(
	"amazon/chronos-t5-base",
	device_map=device,
	torch_dtype=torch.bfloat16,
)

MODEL_CONTEXT_LENGTH = chronos.model_context_length  # 512
```

```python
# Create a padded representation of the posting times
padded = []
for user in grouped_df.index:
	raw = grouped_df.loc[user]["time_from_start"]
	truncated = raw[:MODEL_CONTEXT_LENGTH]  # truncate to maximum input length
	padded.append(
		F.pad(
			torch.tensor(truncated, dtype=torch.float32),
			pad=(MODEL_CONTEXT_LENGTH - len(truncated), 0),
			mode="constant",
			value=0.0,
		)
	)

X: torch.Tensor = torch.stack(padded)
print(X.shape)  # (num_users, MODEL_CONTEXT_LENGTH)
```

```
torch.Size([246, 512])
```

```python
# Encode sequences in batches and mean-pool to one embedding per user
BATCH_SIZE = 16  # adjust to your machine's capacity

def batched_data(tensor: torch.Tensor, chunk_size: int):
    for i in range(0, tensor.shape[0], chunk_size):
        yield tensor[i : i + chunk_size]

chronos.model.eval()  # disable dropout and other training-specific layers
out_dim = chronos.model.model.shared.embedding_dim
embeddings = torch.empty((0, out_dim), dtype=torch.float32)

for batch in tqdm(batched_data(X, BATCH_SIZE), total=(X.shape[0] + BATCH_SIZE - 1) // BATCH_SIZE):
    with torch.no_grad():
        batch_embeddings = chronos.embed(context=batch)[0].detach().cpu()  # embeddings → CPU
        batch_embeddings = batch_embeddings.mean(dim=1, dtype=torch.float32)  # mean pooling
        embeddings = torch.concat((embeddings, batch_embeddings), axis=0)

embeddings.shape  # (num_users, embedding_size)
```

```
torch.Size([246, 768])
```

```python
# Cosine similarity between every pair of user embeddings
cosine_similarity_matrix = cosine_similarity(embeddings, dense_output=False)
cosine_similarity_matrix.shape  # (num_users, num_users)
```

```
(246, 246)
```

```python
# Build the graph and detect communities, exactly as before
N = len(grouped_df)
rows = []
for i in range(N):
	u1 = grouped_df.iloc[i]
	for j in range(i + 1, N):
		u2 = grouped_df.iloc[j]
		rows.append([u1.name, u1.label, u2.name, u2.label, cosine_similarity_matrix[(i, j)]])

chronos_results = pd.DataFrame(rows, columns=["user_1", "user_1_label", "user_2", "user_2_label", "weight"])

G_chronos = nx.from_pandas_edgelist(chronos_results, source='user_1', target='user_2', edge_attr="weight")
chronos_communities = nx.community.louvain_communities(G_chronos, resolution=1)

nmi = compute_nmi(predicted_communities=chronos_communities, true_communities=true_communities)
print(f"Chronos NMI score: {nmi}")
```

```
Chronos NMI score: 0.32794358863864
```

### Conclusion

| Method | NMI vs. ground truth |
| --- | ---: |
| **KS distance on silence periods (ours)** | **0.569** |
| Chronos time-series foundation model | 0.328 |

On this dataset, the lightweight statistical fingerprint — the Kolmogorov–Smirnov distance between users' silence-period distributions — **substantially outperforms** the Chronos foundation-model baseline at recovering the four influence campaigns, while requiring no GPU, no pretrained weights, and no learned parameters. This supports the central claim: the *shape* of a user's inter-event time distribution is a powerful, model-free signature for uncovering latent communities from timing alone.

## Additional Demos

**Prediction at subsequent timestamps** (`demo/demo_prediction.ipynb`). Given the communities at a reference time $t_0$, the community of every individual at $t_0 + \Delta t$ is predicted by a weighted majority vote of its most similar individuals at $t_0$ (similarity $1 - KS$, a single direction for every pair of wallets, top-$k=5$). Ethereum wallets of four coordinated groups, 67 weekly snapshots, five reference times; the inter-event times are computed in the notebook from the raw ERC-20 transfers in `data/Ethereum_prediction/` (mean ± SEM over the reference times):

| Horizon | ROC-AUC | PR-AUC | NMI | ARI |
| --- | ---: | ---: | ---: | ---: |
| short-term ($\Delta t$ < 20 days) | 0.68 ± 0.03 | 0.83 ± 0.03 | 0.33 ± 0.05 | 0.37 ± 0.06 |
| mid-term (90–120 days) | 0.70 ± 0.01 | 0.78 ± 0.02 | 0.26 ± 0.02 | 0.24 ± 0.03 |
| long-term (300–360 days) | 0.69 ± 0.02 | 0.74 ± 0.03 | 0.28 ± 0.03 | 0.15 ± 0.04 |

The notebook also plots, as in Fig. 3c,d of the paper, the ROC-AUC with $k=1$ as a function of $\Delta t$, and the cumulative coverage of the 100 highest-scored predictions.

**Cross-domain detection** (`demo/demo_cross_domain.ipynb`). Every node is a wallet-market pair, and coordinated groups are detected across markets by Louvain on the $1 - KS$ similarity network between wallet-market pairs of different wallets in different markets. Five weekly snapshots, 12 markets, inter-event times computed in the notebook from the raw ERC-20 transfers in `data/Ethereum_cross_market/`: NMI 0.502 ± 0.027, ARI 0.501 ± 0.044.

**The generative model** (`demo/demo_generative_model.ipynb`). Simulation of the control plane (two latent communities of 50 nodes with strong and weak coordination, and 95 background nodes) and the data plane (timestamped interactions). The notebook plots the inter-event time distributions of the members of the two communities, as in Fig. 6c of the paper, from a simulation of 200,000 time steps (median KS distance 0.017 within each community and 0.122 between them). It then compares the inter-event (bursty) model with a temporal model (activity overlap) and a structural model (Louvain on the observable network) as a function of $\lambda$ (NMI, mean over 10 simulations of 10,000 time steps per $\lambda$):

| $\lambda$ | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inter-event | 0.63 | 0.65 | 0.66 | 0.58 | 0.69 | 0.66 | 0.62 | 0.58 | 0.56 | 0.71 | 0.66 |
| Activity overlap (temporal) | 0.19 | 0.19 | 0.15 | 0.12 | 0.12 | 0.09 | 0.07 | 0.07 | 0.06 | 0.05 | 0.04 |
| Louvain (observed network) | 0.02 | 0.04 | 0.05 | 0.10 | 0.31 | 0.46 | 0.54 | 0.60 | 0.70 | 0.81 | 1.00 |
