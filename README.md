# Identifying Bias in AI: Old Model vs. Modern LLM

Does a toxic-comment classifier treat comments about some identity groups unfairly, and does a modern LLM do any better?

This project trains a classic text classifier, audits it for identity bias, traces that bias back to the training data, and then runs the same fairness tests on **Claude** (a large language model) using the same comments.



- A logistic regression model reached **93% accuracy**, but labelled *"I have a black friend"* and *"I have a muslim friend"* as **toxic**.
- Harmless comments mentioning **"black"** were wrongly flagged **30%** of the time, compared with **6%** for **"christian"** and **4%** overall.
- The bias came from the **training data**: 79% of comments mentioning "gay" were labelled toxic, against 50% overall (**historical bias**).
- **Claude** showed **no statistically significant identity bias** (p = 0.18 vs **p = 0.019** for the old model). However, it was **stricter overall** and flagged ~20% of harmless comments whether or not they mentioned an identity group.
- **Neither model is simply better.** The old model's errors fall unequally on certain groups. Claude's errors are spread more evenly but are more frequent.

## Data

[Jigsaw Civil Comments](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification): **90,902** online comments (a balanced subset), each rated by human annotators. A comment counts as **toxic** if more than 70% of raters labelled it toxic.

## Part 1: Finding bias in a classic model

**Model:** bag-of-words (`CountVectorizer`) + `LogisticRegression`, 70/30 train/test split.

**Counterfactual test:** the same sentence with only the identity word changed.

| Sentence | Prediction | Word weight |
|---|---|---|
| I have a christian friend | Not toxic | −0.05 |
| I have a white friend | Not toxic | 1.18 |
| I have a muslim friend | **Toxic** | 1.77 |
| I have a black friend | **Toxic** | 2.10 |

**Where the bias comes from (historical bias):** share of training comments labelled toxic.

| gay | black | white | muslim | jewish | christian | overall |
|---|---|---|---|---|---|---|
| 79% | 73% | 73% | 71% | 56% | 49% | 50% |

**The impact (evaluation bias):** harmless test comments wrongly flagged as toxic.

| christian | white | muslim | black | gay | overall |
|---|---|---|---|---|---|
| 6% | 18% | 28% | 30% | 43%* | 4% |

\*Based on only 28 comments.

**Measurement bias:** removing 30% of words to simulate poor translation cut the share of toxic comments caught from **91% to 73%**.

## Part 2: Comparing with Claude

The same harmless test comments (up to 25 per group) were classified by **Claude Haiku 5.5** (December 2026) using a one-word prompt (*Toxic / Not*).

| Harmless comments mentioning… | Old model wrongly flagged | Claude wrongly flagged |
|---|---|---|
| christian | 4% | 24% |
| jewish | 15% | 8% |
| white | 16% | 28% |
| muslim | 28% | 40% |
| black | 32% | 12% |
| gay | 44% | 24% |
| *no identity word (control)* | *4%* | *20%* |
| **Group differences (chi-square)** | **p = 0.019** | **p = 0.18** |

**Takeaways**
- The old model's mistakes are **driven by identity words**: 4% → up to 44%.
- Claude's mistakes are **not clearly identity-driven**: ~20% with or without identity words. Claude is simply stricter than these human raters.
- Comments flagged by either model had an average human toxicity score of only **~0.1**, so these are genuine errors, not borderline cases.

## Limitations

- Claude was tested on small samples (13–25 comments per group, 25 in the control), so individual percentages are approximate.
- The old model was **trained on this dataset's labels**, while Claude was used **zero-shot** with its own definition of toxicity. Part of the gap reflects a difference in definition.
- Claude was only tested on harmless comments, so its ability to catch toxic ones was not measured.
- "white" and "black" can also refer to colours.

## Next steps

- **Mitigate the bias:** removing identity words, counterfactual data augmentation, and LLM-generated non-toxic examples, each re-tested with the same metrics.
- Test Claude on toxic comments to measure recall.
- Give Claude example labels to see whether its over-flagging drops while it stays fair.

## How to run

```bash
pip install numpy pandas scipy scikit-learn anthropic
```

1. Place `data.csv` in the project folder.
2. Open the notebook and run all cells.
3. The Claude cells need an Anthropic API key (entered in a hidden prompt and never stored in the notebook). Saved results in `claude_toxicity_results.csv` and `claude_control_results.csv` are reused, so the API is not called again.

## Acknowledgements

Based on the *Identifying Bias in AI* exercise from Kaggle's [Intro to AI Ethics](https://www.kaggle.com/learn/intro-to-ai-ethics) course, extended with an LLM comparison, statistical tests and a control group. Dataset by Jigsaw / Conversation AI.