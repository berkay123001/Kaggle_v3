Overview
Modelling cell behavior in response to stimuli and perturbations has been an increasingly popular topic. The so-called virtual cell models promise to navigate, or even replace lab experiments and thus significantly contribute to advances in medical research. However, we are yet to see such a capable model. In fact, we are yet to see a definition of what a good model is - the evaluation of prediction quality itself is not a simple task.

Your objective in this challenge is to predict how a human cancer cell line responds to perturbations induced by CRISPR-interference. We organize this challenge to:

See how capable current models of cell response are.
Evaluate a new metric of prediction quality.
Have fun.
Start

7 days ago
Close
2 months to go
Description
Single-cell RNA-seq has been used to catalog mRNA expression levels of almost all accessible cell types. Summarized in large atlases like CELLxGENE or scBaseCount, this type of data attracts data scientists eager to mine it for biological insights. While the bulk of these datasets contains only information on steady-state cells, the advent of techniques like CROP-seq and pertrub-seq has enabled the generation of very large datasets containing transcriptomes of cells after a CRISPR perturbation. Some of the largest public CROP-seq/perturb-seq datsets include:

Replogle et al., 2022
Nourreddine et al., 2024
Huang et al., 2025
Jiang et al., 2025
Nadig et al., 2025
Song et al., 2025
Zhu et al., 2026

The increasing abundance of such datasets naturally triggers ideas like: Having seen what the perturbation does in one cell type, can we predict what it will do in another?

Initial works in this area suggest it might be possible, yet arguably, a model generating predictions actually useful in practice is yet to be published.

But what makes a prediction useful in practice? The sparse nature of scRNA-seq data, together with mostly sparse effects of perturbations make model evaluation a topic on its own. Several publications, even challenges similar to this one, have introduced different metrics, putting emphasis on different features of the predictions and generating vastly different quality measures.

In this challenge, we want to evaluate how well do current models master the perturbation transfer task: Based on unperturbed transcriptomes of many cell types (publicly available), perturbed transcriptomes of some cell types (publicly available), and a few perturbations in the target cell type (provided here), can you predict the outcomes of arbitrary gene perturbations?

To this end, we have designed a new evaluation metric, which should capture the important information in the sparse and noisy datasets. However, since the question of the ideal metric is far from universally answered, after the end of the challenge, we will publish the best submitted predictions together with ground truth data, so that the community can evaluate the current best predictions using any metric.

Winners will be announced on the High-Content CRISPR Screening Conference in March 2026 in Vienna, Austria.

About the organizer
Myllia Biotechnology is a biotech company based in Vienna, Austria. Its technology platform combines CRISPR perturbation screens with single-cell RNA sequencing in primary human cells to deliver deeply physiologic, mechanistic insights. By generating large-scale, custom perturbation datasets, we enable AI-driven foundation models of virtual cells that infer causal relationships, reveal mechanisms of action, and accelerate unbiased target discovery.

Acknowledgements
Big thanks to members of the Virtual Cell Research Community for valuable feedback - Kendall, Philipp, Mauro and others, as well as to Giovanni for coming up with the name. To discuss everything virtual cell, join the community discord channel.

Evaluation
The metric used in this challenge consists of 2 parts: Weighted Mean Absolute Error Ratio and Weighted Cosine Similarity. Importantly, WMAE is normalized against a baseline prediction (average of the training data). Submissions need to perform better than the baseline in terms of WMAE to get a positive score.

Weighted Mean Absolute Error (WMAE)
Inspired by Mejia et al., we define the WMAE for a single perturbation as:


where 
 and 
 are the vectors of ground-truth and predicted delta expression values across 
 genes and 
 is a vector of nonnegative weights with the same length as 
 and 
, satisfying


The weights vector is calculated using the moderated t-statistic from the limma package.

Let 
 be the vector of moderated t-statistics for a single perturbation. Define


If the perturbation targets gene with index 
, set 
.

Let

We define the weight vector 
 as


Finally, to aggregate over multiple perturbations, we define the WMAE ratio score 
 over 
 perturbations as


Here, 
 is the WMAE for perturbation 
 of the baseline prediction, and 
 is the WMAE for perturbation 
 of the model prediction. The threshold of 5 serves only to safeguard against outlier cases.

In this instance, the baseline prediction is the same for all perturbations and is defined as the arithmetic mean of the log fold-change vectors across the 80 training perturbations. Let 
 denote the log fold-change vector for training perturbation 
, for 
. The baseline prediction vector is


Weighted Cosine Similarity (Wcos)
We define the weighted cosine similarity score 
 between two vectors 
. In our setting, 
 is the single concatenated ground-truth delta vector across all genes in all perturbations of length 
, and 
 is the corresponding concatenated predictions vector.

Let the smoothstep function be defined as

We fix the gating constants 
 and 
. For each coordinate in the concatenated vectors 
, we define
and the (smooth) gate weight

Let 
 denote the squared weights. Then the weighted cosine similarity is


(If the denominator is zero, define 
.)

The scoring metric
The final score used in this is the multiplication of the aggregated WMAE ratio scores and the weighted cosine.


See the implementation

Prizes
Total Prizes Available: 3500 EUR

1st Place - 2000 EUR
2nd Place - 1000 EUR
3rd Place - 500 EUR
Winners will be announced on the High-Content CRISPR Screening Conference in March 2026 in Vienna, Austria.

FAQs
Can I use external datasets?
Yes, without limits. See the rules for details.

What about private datasets?
Private datasets are allowed. See the rules for details.

Do I need to submit/licence/publish my code/model/data ?
No. You only grant us the permission to use the predicted values you submit. See the rules for details.

Even if I'm eligible for a prize?
Still no. Winners are only asked to submit a high-level description of the methods and data used. See the rules for details.

How does the public/private leaderboard work?
The public leaderboard is based on predictions of 60 perturbations. The private leaderboard (final evaluation) will be based on 60 different perturbations, whose gene symbols will be released one week before the end of the challenge. See the data section for details.

What type of values should I submit?
Delta expression on log2 scale. See the data section for details.

How are the training and ground-truth datasets normalized?
Log1p-normalization, followed by simple arithmetic mean per perturbation. See the data section for details.

Will you release the ground-truth data after the end of the contest?
Yes, we will release the test dataset ground-truth, as well as the winning predictions.

Will you publish the high-level methods descriptions submitted by the winners?
Yes.

Citation
Myllia Biotechnology. Myllia| Echoes of Silenced Genes: A Cell Challenge. https://kaggle.com/competitions/echoes-of-silenced-genes, 2026. Kaggle.