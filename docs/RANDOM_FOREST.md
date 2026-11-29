# Random Forest Implementation and Evaluation

**Contributor:** Sahila Sariyeva  
**Project:** Human Activity Recognition — Group 8

## Methodology

- Random Forest classifier with 561 input features and six activity classes.
- Official UCI HAR participant-separated training and testing splits.
- Training: 7,352 samples from 21 participants.
- Testing: 2,947 samples from 9 participants.
- No participant overlap.
- Seven-fold grouped cross-validation on training data only.
- Hyperparameter selection based on macro-F1.
- Random seed: 42.

## Reproduced Results

The GitHub pipeline was successfully executed using scikit-learn 1.8.0.

| Metric | Result |
|---|---:|
| Number of trees | 100 |
| Maximum depth | 20 |
| Minimum samples per leaf | 1 |
| CV macro-F1 | 90.51% |
| Test macro-F1 | 92.62% |
| Test accuracy | 92.77% |
| 95% macro-F1 confidence interval | 88.85–95.80% |
| Median training time | 18.0114 s |
| Median prediction time | 0.0669 s |
| Misclassified samples | 213 |

## Error Analysis

The model correctly classified all 537 LAYING samples. Confusion between SITTING and STANDING accounted for 95 of the 213 classification errors (44.60%).

## Reproducibility

Environment:

- Google Colab CPU
- Python 3.13.18
- NumPy 2.4.6
- Pandas 2.2.3
- Scikit-learn 1.8.0

The dataset must be extracted into `data/UCI HAR Dataset/`. If the repository contains an empty file named `data`, rename or remove that placeholder locally before creating the dataset directory.

Run from the repository root:

`python -m src.random_forest_pipeline`

Run the unit tests:

`python -m unittest discover -s tests -p "test_random_forest_pipeline.py" -v`

All three unit tests passed under both scikit-learn 1.6.1 and 1.8.0.

## Previous Experimental Results

The original Colab experiment using scikit-learn 1.6.1 achieved 92.14% macro-F1 and 92.26% accuracy with 50 trees and a maximum depth of 20.

The subsequent GitHub verification selected 100 trees through training-only cross-validation. Differences between the two experiments may reflect software versions or implementation differences. The precise cause has not been isolated.

## Limitations

- Evaluation includes only nine held-out participants.
- Similar body postures remain challenging to distinguish.
- Execution times depend on hardware and runtime conditions.
- The confidence interval reflects uncertainty across test participants.

## Contribution

Random Forest implementation, hyperparameter tuning, participant-separated evaluation, unit testing, error analysis, confidence interval estimation, runtime measurement, and reproducibility documentation.
