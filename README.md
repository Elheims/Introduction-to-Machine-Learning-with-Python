# Introduction to Machine Learning with Python

Code reproduction and theory notes for ***Introduction to Machine Learning with Python: A Guide for Data Scientists*** by Andreas C. Müller and Sarah Guido (O'Reilly).

Individual assignment: *Tugas 2*, Machine Learning class. Each chapter has one notebook with:

1. a **summary** of the chapter,
2. the **theory** behind every concept, in Markdown next to the code,
3. the book's **code, reproduced and executed**, with outputs saved,
4. a **comparison with the book** at the end: which results match, which differ, and why.

Cells labelled **Extension** are not in the book. They test its claims, compute methods by hand, or go one step further.

## Chapters

| # | Notebook | In one sentence |
|---|---|---|
| 1 | [Introduction](01_introduction.ipynb) | A first complete model: classifying iris flowers |
| 2 | [Supervised Learning](02_supervised_learning.ipynb) | The main algorithms, and the balance between underfitting and overfitting |
| 3 | [Unsupervised Learning and Preprocessing](03_unsupervised_learning.ipynb) | Scaling, PCA, NMF, t-SNE and clustering: learning without answers |
| 4 | [Representing Data and Engineering Features](04_representing_data.ipynb) | Good features often matter more than the model |
| 5 | [Model Evaluation and Improvement](05_model_evaluation.ipynb) | Cross-validation, grid search and the right metric |
| 6 | [Algorithm Chains and Pipelines](06_pipelines.ipynb) | Preprocessing and model as one object, without information leaks |
| 7 | [Working with Text Data](07_text_data.ipynb) | From 50,000 movie reviews to numbers |
| 8 | [Wrapping Up](08_wrapping_up.ipynb) | Everything around the model, and how to write your own estimator |

## Main findings

Almost all results of the book could be reproduced, although the libraries have changed a lot. The differences are explained in each notebook. In some places the code shows something else than the book says:

| Chapter | The book | What the code shows |
|---|---|---|
| 2 | The best models make the same four mistakes | Equal scores, but different mistakes (with current versions) |
| 3 | PCA improves the face recognition | The gain comes from whitening, not from PCA itself |
| 5 | Code for nested cross-validation | Test data gets into the parameter search |
| 5 | "Test set accuracy: 1.000" | This is the AUC. The accuracy is 0.896 |
| 6 | Polynomials of degree 3 are much worse | Only with too little regularization |
| 7 | Reviews with 6 stars or more are positive | It is 7 or more, and reviews with 5 or 6 stars are missing |
| 7 | Formula for tf-idf | The "+1" is in the wrong place |
| 8 | Template for own estimators | It ignores its parameters, and its class order breaks classifiers in current versions |

## Chapter overviews

### Chapter 1: Introduction

Notebook: [`01_introduction.ipynb`](01_introduction.ipynb)

Why learning from examples beats handwritten rules, and how **supervised** learning (known answers) differs from **unsupervised** learning (no answers). After a short tour of NumPy, SciPy sparse matrices, matplotlib and pandas, the chapter builds a first complete model: classifying **iris flowers** with **k-nearest neighbors**. It introduces the workflow used in the rest of the book: look at the data, split it into training and test sets, `fit`, `predict`, and `score`. Test accuracy is 0.97, the same as in the book.

Extensions: sparse versus dense memory use, the effect of not shuffling, k-NN computed by hand, and how much the score varies between random splits.

### Chapter 2: Supervised Learning

Notebook: [`02_supervised_learning.ipynb`](02_supervised_learning.ipynb)

The main supervised algorithms, compared through one idea: the balance between **underfitting** and **overfitting**.

- **Simple models:** k-nearest neighbors, linear regression, ridge (L2) and lasso (L1), logistic regression, linear SVMs, naive Bayes.
- **Trees:** decision trees, which are easy to explain but overfit, and two ways to combine many of them: **random forests** (averaging) and **gradient boosting** (step-by-step correction).
- **Complex boundaries:** kernel SVMs and **neural networks**, which both need scaled data.
- **Uncertainty:** how certain a classifier is, and why certain does not mean correct.

For each model the notebook explains how it learns, which parameter controls its complexity, and its strengths and weaknesses. Most scores match the book. The few that differ are listed at the end of the notebook with the reason.

Extensions include: least squares, the first tree split, gradient boosting, the SVM formula and a neural network's forward pass, each computed by hand and compared with scikit-learn; post-pruning; a calibration check; and all models compared on 20 random splits.

### Chapter 3: Unsupervised Learning and Preprocessing

Notebook: [`03_unsupervised_learning.ipynb`](03_unsupervised_learning.ipynb)

What can be learned from data **without answers**, and how to prepare data for other models.

- **Scaling:** four ways to bring features to the same scale, and why the test set must be transformed with what was learned from the training set.
- **PCA:** rotates the data and keeps the directions with the most variance. Used to draw 30 features in one plot, and to compare face images.
- **NMF:** splits data into parts that are only added together, for example mixed signals into their sources.
- **t-SNE:** draws a 2D map in which similar items stay neighbors.
- **k-means:** groups points around centers. Fast and simple, but only finds round groups.
- **Agglomerative clustering:** merges the most similar groups step by step, which can be drawn as a tree (dendrogram).
- **DBSCAN:** finds crowded regions of any shape and marks outliers as noise.
- **Evaluating clusters:** why accuracy does not work, and why a high score does not mean that the groups are useful. All three algorithms are compared on face images.

Extensions include: the scalers and PCA computed by hand, how many components are enough, whether PCA or whitening improves the face recognition (it is whitening), why NMF with 500 components fails with the default settings, and how to read a t-SNE map; for clustering, k-means computed by hand, which algorithm fits which shape, and a stability check. That check shows that the k-means clusters of the whitened face images are hardly more stable than clusters of random numbers.

### Chapter 4: Representing Data and Engineering Features

Notebook: [`04_representing_data.ipynb`](04_representing_data.ipynb)

How to turn raw data into features that a model can use well. This often matters more than fine-tuning the model.

- **Categorical variables:** one-hot encoding turns text such as an occupation into columns of zeros and ones.
- **Binning, interactions and polynomials:** make linear models more flexible. Trees rarely need them.
- **Transformations:** the logarithm tames counts with a few very large values.
- **Automatic feature selection:** three ways to find the useful features among many.
- **Expert knowledge:** predicting bike rentals from a timestamp fails completely, but works well with the hour and the day of the week, using the same model.

Extensions include: why numbering the categories makes a linear model useless, how a careless encoding mixes up columns without an error, a cross-validated comparison of all the binning variants, the ANOVA test computed by hand, and repeated experiments that check two claims of the book: whether interactions hurt a random forest (usually not), and how much feature selection helps (a lot with thousands of useless features, little otherwise).

### Chapter 5: Model Evaluation and Improvement

Notebook: [`05_model_evaluation.ipynb`](05_model_evaluation.ipynb)

How to measure whether a model is good, and how to make it better without fooling yourself.

- **Cross-validation:** several splits instead of one, for a much more stable estimate. Special versions for sorted data and for samples that belong together.
- **Grid search:** tries all combinations of parameters. The test set must stay out of this choice.
- **Metrics for two classes:** confusion matrix, precision, recall, f1-score, precision-recall curves, ROC curves and AUC, and why accuracy fails when one class is rare.
- **Other metrics:** several classes and regression, and how to use any metric in a grid search.

Extensions include: how much luck is in a single split, how choosing on the test set makes pure chance look like skill, random search, thresholds chosen with cross-validation, and the meaning of AUC checked by counting pairs. The notebook also corrects two real errors in the book: its nested cross-validation code lets test data into the parameter search, and one "accuracy" of 1.000 is really the AUC (the accuracy is 0.896).

### Chapter 6: Algorithm Chains and Pipelines

Notebook: [`06_pipelines.ipynb`](06_pipelines.ipynb)

How to put preprocessing and model into one object, the **pipeline**, and why this is more than a convenience.

- **Information leakage:** if a step learns from all the data before cross-validation, the scores are too good. With feature selection on pure random numbers, the wrong way gives an R² of 0.91, the right way -0.25.
- **Pipelines:** one `fit` learns all steps, one `predict` applies them. No step can be forgotten or learned again from new data.
- **Tuning everything together:** one grid search chooses the preprocessing, the parameters and even the model.

With the library's old default settings, all scores match the book. Extensions include: what typical preprocessing mistakes cost, why the leak produces such a high score, a small pipeline class written by hand, and saving time by caching slow steps. One conclusion of the book is refined: polynomial features of degree 3 are "much worse" only because its grid stops too early; with stronger regularization they come close to degree 2.

### Chapter 7: Working with Text Data

Notebook: [`07_text_data.ipynb`](07_text_data.ipynb)

How to turn text into numbers, shown on 50,000 IMDb movie reviews: is a review positive or negative?

- **Bag of words:** count the words and forget their order. This alone gives 88% accuracy.
- **Improvements:** drop rare words, weight words with **tf-idf**, and count pairs of words (**n-grams**), so that "not worth" and "well worth" are different. The best model reaches 90% on the test set.
- **Stemming and lemmatization:** treat forms of the same word as one feature. This helps a little when there is little data.
- **Topic modeling (LDA):** finds themes such as musicals, war films or bad reviews without any labels.

Extensions include: why a stop word list makes the result worse, which reviews the model gets wrong, stemming against lemmatization on 20 random splits, and topics as features: with only 50 labeled reviews they clearly beat word counts. Reviews of the same movie make normal cross-validation too optimistic. The notebook also corrects two mistakes in the book: how the reviews were labeled (7 stars or more, not 6), and the tf-idf formula.

### Chapter 8: Wrapping Up

Notebook: [`08_wrapping_up.ipynb`](08_wrapping_up.ipynb)

Everything around the model: which questions to ask first, when people should decide instead of the model, what changes in a real product, how to test with real users, and how to write your own scikit-learn step. The chapter has almost no code, so its advice is tested with small experiments.

Extensions include: what a perfect model would be worth, a model that decides only the cases it is certain about (almost 99% correct on half of the cases), how many users an A/B test needs and why looking at it every day is a mistake, a self-written transformer that passes all of scikit-learn's official checks, combining two imprecise sensors, and learning from a file piece by piece.

The notebook also shows two problems in the book's template for own estimators. With current versions of scikit-learn, a classifier written in this way scores 0% instead of 93% in cross-validation, without any warning. At the end, one table lists the main lesson of every chapter, and another one the most important corrections to the book.

## How to run

Requires Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Most notebooks run in one to six minutes. Chapter 7 needs about 20 minutes, because it processes 50,000 reviews many times.

The versions are pinned because newer releases break or silently change some of the book's code; the reasons are in [`requirements.txt`](requirements.txt). [`compat.py`](compat.py) applies the book's plot style, fixes small problems in the authors' `mglearn` helper library (and one NMF setting in Chapter 3), and loads the Boston Housing data, which scikit-learn no longer includes. Datasets are downloaded the first time they are needed: Boston Housing to `data/`, and the face images of Chapter 3 (about 240 MB) and the movie reviews of Chapter 7 (84 MB, 50,000 small files after unpacking) to scikit-learn's own data folder, `scikit_learn_data` in your home directory. The census and bike data of Chapter 4 come with `mglearn`.

Some diagrams in Chapter 2 also need the [Graphviz](https://graphviz.org/download/) program (on Windows: `winget install --id Graphviz.Graphviz`). `compat.py` finds it in its default Windows folder; on other systems, `dot` must be on `PATH`.

The images in the saved notebooks are compressed, so that GitHub can display them. Running a notebook again produces them in full size.

## Credits

The book, its example code and the `mglearn` library are by Andreas C. Müller and Sarah Guido; their notebooks are at [amueller/introduction_to_ml_with_python](https://github.com/amueller/introduction_to_ml_with_python). An AI assistant (Claude) was used in preparing this repository.
