# When Machine Learning Fails
## Diagnosing and Repairing Shortcut Learning in a Non-Linear Model

---

| | |
|---|---|
| **Dataset** | UCI Online Shoppers Purchasing Intention (UCI 468) |
| **Model family** | Random Forest — tree-based ensemble |
| **Main failure mode** | Shortcut learning / spurious correlation |
| **Bonus failure mode** | Class imbalance |
| **Course** | Introduction to Artificial Intelligence and Machine Learning |
| **Institution** | École Centrale Casablanca — ECC Spring 2026 |
| **Team** | KAMBIRE Eric, YOUGBARE Ariste, KAMILI EL Houssine |
| **Date** | May 2026 |

---

> **Key result :** a Random Forest reaches **0.900 ± 0.006** accuracy in the normal test setting, but when `PageValues` is set to zero at inference, purchase recall collapses from **0.525 ± 0.023** to **0.002 ± 0.001**. Removing `PageValues` and selecting a recall-oriented threshold gives a corrected model whose purchase recall remains **0.823 ± 0.046** whether `PageValues` is present or masked.

---

## 1. Research Question and Chosen Dataset

**Research question.** Does a non-linear model trained on the Online Shoppers Purchasing Intention dataset rely on `PageValues` as a shortcut for the `Revenue` label, so that its apparently strong in-distribution performance collapses when `PageValues` is unavailable or unstable at inference time? If yes, can a corrected pipeline that removes `PageValues` and uses a validation-selected, recall-oriented decision threshold be more robust under the same counterfactual deployment?

This question is **falsifiable**. The shortcut hypothesis would be contradicted if masking or permuting `PageValues` produced no substantial degradation, if `PageValues` were not dominant in the feature diagnostics, or if perturbing unrelated control features caused a similar degradation.

The chosen dataset is **UCI Online Shoppers Purchasing Intention (UCI 468)**. The task is binary classification: predict whether a web session ends in a purchase (`Revenue = True`). The dataset contains **12,330 sessions** and **17 predictor features**. The target distribution is imbalanced: 10,422 non-purchase sessions and 1,908 purchase sessions, so purchase sessions represent only **15.5%** of the data. This dataset is well suited to the project because it naturally admits shortcut learning, temporal/month effects, and class imbalance.

**Table 1. Dataset and modeling setup.**

| Item | Value used in the project |
|---|---|
| Task | Binary classification of purchase intention |
| Target | `Revenue`: False = no purchase, True = purchase |
| Instances | 12,330 web sessions |
| Predictors | 17: behavioral counts/durations, analytics metrics, month, traffic and visitor metadata |
| Positive class | 1,908 sessions = 15.5% |
| Negative class | 10,422 sessions = 84.5% |
| Main diagnostic feature | `PageValues`, treated as an unstable shortcut candidate |
| Non-linear model | Random Forest, a tree-based ensemble |

![Figure 1. Class distribution](figures/fig01_class_distribution.png)
*Figure 1. The positive class is rare, which makes aggregate accuracy misleading.*

![Figure 2. PageValues by class](figures/fig02_pagevalues_by_class.png)
*Figure 2. `PageValues` is far larger in purchase sessions, suggesting a possible shortcut.*

The framing follows the ML lifecycle studied in class: define the target and objective, inspect the data, choose a model family, fit parameters on the training set, tune decisions on validation data, and evaluate once on held-out test data. Categorical identifiers such as `Browser`, `Region`, `TrafficType`, `OperatingSystems`, `Month`, `VisitorType` and `Weekend` are one-hot encoded rather than interpreted as ordinal numeric quantities.

---

## 2. Reference Model and Observed Symptom

**Reference model.** The reference model is a Random Forest classifier using all available predictors, including `PageValues`. It is intentionally not class-weighted and uses the standard 0.5 decision threshold. Categorical features are one-hot encoded, and numerical features are passed through unchanged. The experiment is repeated over **five fixed random seeds** with a stratified train/validation/test protocol.

**Observed symptom.** In the normal test setting the reference model appears strong: accuracy is **0.900 ± 0.006**, PR-AUC is **0.725 ± 0.024**, and purchase recall is **0.525 ± 0.023**. However, when `PageValues` is set to zero at inference time, accuracy remains deceptively high at **0.845 ± 0.000** because most sessions are non-purchases, while purchase recall collapses to **0.002 ± 0.001**. This is a catastrophic failure for the business-relevant class: almost every purchasing session is missed.

**Table 2. Main results, mean ± std over five random seeds.**

| Pipeline / scenario | Accuracy | Purchase recall | F2 | PR-AUC |
|---|---|---|---|---|
| Broken RF, normal | 0.900 ± 0.006 | 0.525 ± 0.023 | 0.559 ± 0.023 | 0.725 ± 0.024 |
| Broken RF, `PageValues=0` | 0.845 ± 0.000 | **0.002 ± 0.001** | 0.003 ± 0.001 | 0.303 ± 0.010 |
| Broken RF, permute `PageValues` | 0.792 ± 0.005 | 0.121 ± 0.012 | 0.132 ± 0.013 | 0.218 ± 0.006 |
| Broken RF, permute `Weekend` | 0.899 ± 0.006 | 0.522 ± 0.022 | 0.556 ± 0.022 | 0.722 ± 0.026 |
| **Corrected RF, normal** | 0.616 ± 0.034 | **0.823 ± 0.046** | 0.577 ± 0.010 | 0.367 ± 0.028 |
| **Corrected RF, `PageValues=0`** | 0.616 ± 0.034 | **0.823 ± 0.046** | 0.577 ± 0.010 | 0.367 ± 0.028 |

![Figure 3. Confusion matrix — broken model, normal test](figures/fig06_cm_broken_normal.png)
*Figure 3. Normal test: the broken model detects some purchases, but already misses many of them.*

![Figure 4. Confusion matrix — broken model, masked](figures/fig07_cm_broken_masked.png)
*Figure 4. Counterfactual deployment: once `PageValues` is masked, the broken model almost never predicts purchase.*

---

## 3. Causal Hypothesis and Controlled Experiment

**Causal hypothesis.** `PageValues` acts as a shortcut: the model is not only learning general browsing behavior but also exploiting an analytics-derived feature that is strongly associated with the outcome. If this feature is unavailable, delayed, recomputed differently, or shifted in production, the learned decision rule is no longer valid.

**Controlled test.** The experimental control is the normal held-out test set. The treatment is a test-time intervention on `PageValues` while keeping the training data, trained model, labels and all other features fixed. Two interventions are used:
- **Setting `PageValues` to zero** — models a feature being unavailable or delayed at inference
- **Randomly permuting `PageValues`** across test rows — a less extreme perturbation

A **negative control** permutes `Weekend`, a weak contextual feature that should not carry the same shortcut. A second contextual control permutes `Month`, because the project statement explicitly suggests month-based shortcuts for this dataset; the effect is small compared with `PageValues`.

This design **isolates the suspected cause**. If the failure were caused only by random seed variability or by a generic sensitivity to perturbation, then permuting `Weekend` or `Month` would cause a comparable collapse. That is not observed. `PageValues` perturbation is the only treatment that drives recall close to zero under the default decision rule.

**Table 3. Top grouped feature importances in the broken model (seed 4).**

| Grouped feature | Random Forest impurity importance |
|---|---|
| `PageValues` | **0.315** |
| `ExitRates` | 0.083 |
| `ProductRelated_Duration` | 0.082 |
| `ProductRelated` | 0.070 |
| `Month` | 0.060 |
| `Administrative_Duration` | 0.054 |

![Figure 5. Grouped feature importance](figures/fig09_grouped_feature_importance.png)
*Figure 5. `PageValues` is the dominant grouped feature in the broken model — 4× more important than the second feature.*

![Figure 6. Recall shortcut failure](figures/fig04_recall_shortcut_failure.png)
*Figure 6. The `PageValues` intervention causes a collapse in purchase recall; the `Weekend` control does not.*

With `PageValues` **permuted**, purchase recall drops from **0.525 ± 0.023** to **0.121 ± 0.012** and PR-AUC drops from **0.725 ± 0.024** to **0.218 ± 0.006**. With `PageValues` **set to zero**, recall is only **0.002 ± 0.001**. By contrast, permuting `Weekend` leaves recall approximately unchanged at **0.522 ± 0.022**. The controlled experiment therefore supports the shortcut hypothesis.

---

## 4. Proposed Correction and Evaluation

**Correction.** The corrected pipeline attacks the identified cause rather than only masking the symptom. It removes `PageValues` from the feature set, so the model cannot rely on the unstable shortcut. Because removing the shortcut makes the class imbalance more visible, the corrected Random Forest uses:

| Correction | Rationale |
|---|---|
| Remove `PageValues` | Eliminates the unstable shortcut |
| `class_weight="balanced_subsample"` | Compensates for class imbalance made more visible |
| `max_depth=10`, `min_samples_leaf=10` | Shallower hypothesis space, reduces overfitting |
| Threshold selected on val to maximize **F2** | Prioritizes recall — missed purchases cost more than false alerts |

**Evaluation.** The corrected model is not designed to win aggregate accuracy. It is designed to **remain usable when the shortcut breaks**. Under the same `PageValues=0` counterfactual, corrected purchase recall is **0.823 ± 0.046** and F2 is **0.577 ± 0.010**. The same values are obtained in the normal and masked settings because `PageValues` is not used. This **invariance is the central repair**: the corrected model is less accurate overall, but it no longer collapses under the failure mode that the experiment exposed.

![Figure 7. Before/after metrics](figures/fig05_before_after_metrics.png)
*Figure 7. The corrected model sacrifices aggregate accuracy but preserves recall and F2 under the `PageValues` counterfactual.*

![Figure 8. Confusion matrix — corrected model, masked](figures/fig08_cm_corrected_masked.png)
*Figure 8. Corrected model under `PageValues` masking: many false positives remain, but purchase detection no longer collapses.*

**Interpreting the trade-off.** The corrected PR-AUC is lower than the broken model's normal PR-AUC because `PageValues` is genuinely predictive in the static dataset. The purpose of the correction is not to claim that `PageValues` is useless; it is to avoid a fragile deployment assumption. If a production system can prove that `PageValues` is available, stable and not label-leaking at the required prediction time, then the business might keep it. If not, the robust model is the safer choice.

**Brief bonus investigation: class imbalance.** The second failure mode is treated briefly. The positive class is artificially downsampled in the training data to 15%, 10%, 5% and 2%, while the test set is unchanged. The unweighted Random Forest with a 0.5 threshold collapses toward the majority class as imbalance becomes severe: purchase recall falls from **0.500 ± 0.007** at 15% positives to **0.031 ± 0.015** at 2% positives. The weighted, stable model with a validation-selected F2 threshold remains much more recall-oriented, with **0.818 ± 0.106** recall at 2% positives. This supports the course warning that high accuracy can hide rare-class failure.

![Figure 9. Bonus — imbalance stress test](figures/fig10_bonus_imbalance_recall.png)
*Figure 9. Bonus stress test: unweighted recall collapses as the positive class becomes rarer.*

---

## 5. Threats to Validity

**Random variability.** The main experiment uses five seeds and reports standard deviations, but more seeds would improve precision. The main conclusion is stable because the `PageValues` collapse is orders of magnitude larger than the seed-to-seed variation.

**Test-set size.** Each test split has about 2,466 sessions and about 382 positive sessions. This is enough to see the collapse, but confidence intervals would be preferable for production decisions.

**Counterfactual realism.** Setting `PageValues` to zero is a deliberately harsh deployment simulation. It models a feature being unavailable or delayed, not every possible real-world shift. The permutation test partly addresses this by using a less extreme perturbation.

**Feature semantics.** The interpretation that `PageValues` is unstable depends on when the feature is computed in a real e-commerce system. If `PageValues` is available before the decision and is stable across time, removing it may be unnecessarily conservative.

**Confounding.** The corrected model changes several things at once: it removes `PageValues`, adds class weighting, regularizes tree complexity and changes the threshold. The invariance to `PageValues` specifically comes from feature removal, while the recall improvement also depends on weighting and threshold selection.

**Feature importance bias.** Impurity-based Random Forest importances can be biased toward continuous features. That is why the report also uses controlled masking and permutation, which are stronger evidence than importance alone.

**Generalization beyond this dataset.** The conclusion is dataset-specific. The broader lesson is not that `PageValues` is always bad, but that analytics features with downstream semantics must be stress-tested before deployment.

**Data leakage.** All preprocessing is fitted inside scikit-learn pipelines on the training split only. The test set is not used for threshold selection. The remaining leakage risk is semantic: whether `PageValues` itself encodes information that would not be available at prediction time.

---

## 6. Conclusion and What You Learned

The project forced a non-linear model to fail in a controlled way. The reference Random Forest looks excellent under a random test split, but the controlled `PageValues` intervention reveals a catastrophic shortcut: the model stops detecting purchases when the shortcut is unavailable. The corrected model removes the shortcut and uses a decision rule aligned with the rare purchase class. It is less impressive on aggregate accuracy, but it is more robust to the specific failure mode under investigation.

The main lesson is that **a high benchmark score is not an explanation**. A model can be accurate for the wrong reason. Debugging machine learning systems requires:
1. A precise research question
2. A falsifiable causal hypothesis
3. A control condition
4. A targeted correction
5. A self-critical validity analysis

This is exactly the difference between simply training a model and understanding why it can be wrong.

---

## References

- Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. DOI: 10.24432/C5F88Q. Licensed under CC BY 4.0.
- Sakar et al. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks*.
- ECC Spring 2026 course lectures on ML lifecycle, feature engineering, train/validation/test evaluation, non-linear models and ensemble learning.
- ECC Spring 2026 mini-project brief: *When Machine Learning Fails*.
