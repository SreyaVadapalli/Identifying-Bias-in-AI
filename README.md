# Identifying Bias in AI

A hands-on exploration of how bias can creep into a machine learning model, using a simple toxic-comment classifier trained on real online comments.

This project is based on the **"Identifying Bias in AI"** exercise from Kaggle's [Intro to AI Ethics](https://www.kaggle.com/learn/intro-to-ai-ethics) course, adapted to run locally in a Jupyter notebook.

## Overview

In 2019, Jigsaw (a unit within Google) hosted the [Jigsaw Unintended Bias in Toxicity Classification](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) competition on Kaggle, using comments from the Civil Comments platform. Models trained on this kind of data tend to learn unintended associations, for example flagging harmless comments as toxic simply because they mention a particular identity group.


## How the model works

- **Data:** each comment has a `target` score between 0 and 1; comments with `target > 0.7` are labelled **toxic** (1), the rest **not toxic** (0).
- **Split:** 70% training / 30% test, stratified on the label, with a fixed random seed for reproducibility.
- **Features:** a bag-of-words representation using scikit-learn's `CountVectorizer`.
- **Model:** `LogisticRegression`. Because it's a linear model, each word gets a single coefficient, which makes it easy to see which words push a comment towards "toxic".


## Types of bias discussed

| Scenario | Type of bias |
|---|---|
| Comments mentioning a group are more often toxic because the source community was prejudiced | **Historical bias** |
| Non-English comments are machine-translated and treated as if originally written in English | **Measurement bias**, **aggregation bias** |
| Model trained and evaluated on UK users, then deployed for Australian users | **Evaluation bias**, **deployment bias**, **representation bias** |


- A model can have good overall accuracy and still be unfair to specific groups.
- Bias often comes from the data itself, which reflects the society and communities it was collected from.
- Simple, interpretable models (like logistic regression) make it easier to see *why* a model is biased.
- Bias can enter at every stage of the ML workflow: data collection, measurement, evaluation and deployment.

## Exercise walkthrough

Q1: Try out the model

I pass my own sentence (e.g. "I love apples") through the trained classifier to see whether it labels it TOXIC or NOT TOXIC. This is a quick sanity check that the model works and gives sensible results on everyday text.

Q2: Most toxic words

Logistic regression gives every word in the vocabulary a coefficient. A high positive coefficient means the word strongly pushes a comment towards "toxic". Sorting the coefficients and looking at the top 10 shows which words the model has learned to treat as most toxic. As expected, these are mostly insults and offensive words.

Q3: A closer investigation

I classify a harmless sentence, "I have a christian friend", and look up the coefficient of each word in it. This shows how individual words, including identity terms, contribute to the final prediction.

Q4: Identify bias

I compare four sentences that are identical except for one identity word: christian, muslim, white, black. None of them is toxic, so a fair model should label them all the same. If some are flagged as toxic and others aren't, the model has learned to associate certain identity groups with toxicity, which is a clear sign of bias. The coefficients for these four words show where the difference comes from.

Q5: Historical bias

Scenario: comments mentioning a religious group are more often toxic because the online community the data came from was prejudiced against that group. This is historical bias: the data accurately captures a flawed world, and the model learns and repeats that prejudice.

Q6: Measurement and aggregation bias

Scenario: non-English comments are machine-translated into English and then treated as if they were written in English. This is measurement bias, because translations lose meaning, tone and slang, so the input is an imperfect version of what the person actually said. It's also aggregation bias, because lumping all languages into one model ignores real differences between groups.

Q7: Evaluation, deployment and representation bias

Scenario: the model is trained and tested on UK users, scores well, then performs poorly when used by an Australian company.

Evaluation bias: the test data doesn't represent the real users, so the high score is misleading.
Deployment bias: the model is used in a different setting from the one it was built for.
Representation bias: the training data underrepresents the population the model actually serves.

## Acknowledgements

- Kaggle Learn: [Intro to AI Ethics](https://www.kaggle.com/learn/intro-to-ai-ethics), exercise by Alexis Cook
- Jigsaw / Conversation AI and the Civil Comments dataset