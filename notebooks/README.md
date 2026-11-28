# Leaf Classification with an Unknown Class

This project builds an image classification system that identifies the species of a tree leaf from a photograph. It recognises **five species** (Mango, Lemon, Guava, Jamun, Pomegranate) and can answer **Unknown** when a photo does not look enough like any of them, which helps when the input is a different plant or not a leaf at all.

We built and compared three models: a baseline Random Forest, an improved Random Forest, and a MobileNetV2 transfer-learning model. **Our final model is Model 2: a Random Forest on 122 hand-made colour, texture and shape features, with a confidence threshold for the Unknown answer.**

## Final model at a glance

| Measure (333 held-out test photos) | Result |
|---|---|
| Accuracy | **94.89%** |
| Macro-F1 | **0.9485** |
| Unseen plant species correctly rejected as Unknown (428 photos) | **95.8%** |
| Non-leaf stress images rejected as Unknown (30 photos) | 100% |
| Accuracy on the leaves it chooses to answer (threshold 0.65) | 99.6% |
| Real leaves rejected as Unknown (the price of the Unknown answer) | 22.2% |

## Repository structure

```
LEAF_CLASSIFICATION/
├── dataset/images/        Dataset notes (the full archive is too large for GitHub)
├── models/                Saved model files and notes
├── notebooks/
│   ├── README.md
│   ├── leaf_classification.ipynb   Model 1: baseline Random Forest, 34 features
│   ├── model 2.ipynb               Model 2: FINAL, Random Forest, 122 features + Unknown
│   └── mobilenet.ipynb             MobileNetV2 transfer learning
├── requirements.txt       Python dependencies
└── .gitignore
```

## Dataset

- The archive holds 4,502 leaf photos in 67 folders (healthy and diseased leaves of many plants). Photos are 6000 × 4000 pixels, shot on a dark background.
- Healthy and diseased folders are merged for each species. After checking for corrupt files and exact duplicates, we use **2,269 photos** of the five target species:

| Species | Photos |
|---|---|
| Mango | 434 |
| Lemon | 236 |
| Guava | 418 |
| Jamun | 623 |
| Pomegranate | 558 |

- Seven other plants in the archive (Alstonia, Arjun, Bael, Basil, Chinar, Jatropha, Pongamia) are **never used for training**. They are used only to tune and test the Unknown rule, with different species for tuning and for testing.
- The archive is about 6.7 GB, so it is not stored in this repository. Source: [Plant Leaves for Image Classification](https://www.kaggle.com/datasets/csafrit2/plant-leaves-for-image-classification) on Kaggle (author: csafrit2). Download the archive from Kaggle and keep it as a single ZIP file.

## How the final model works (Model 2)

1. **Check the data.** Corrupt files and exact duplicates are removed (none were found among the 2,269 target photos).
2. **Split fairly.** Near-identical photos are kept together, so the same leaf never appears in both training and testing: 1,583 train, 353 validation, 333 test photos (about 70/15/15).
3. **Resize and isolate the leaf.** Each photo is resized to 128 × 128 and the green leaf is separated from the dark background. If that fails, a central ellipse is used instead.
4. **Measure 122 features per leaf**, cached so extraction runs only once:

| Group | Features | What it captures |
|---|---|---|
| Colour | 58 | HSV and RGB histograms, mean and spread, on leaf pixels only |
| Texture | 13 | Local texture after lighting correction, grey-level statistics, vein edge density |
| Shape | 14 | Area, elongation, solidity, circularity and 7 Hu moments (unaffected by rotation or size) |
| Vein pattern | 36 | HOG descriptor on a leaf crop turned upright |
| Flag | 1 | Marks photos where leaf isolation failed |

5. **Classify.** A Random Forest with 300 trees and balanced class weights outputs a probability for each species.
6. **Decide Unknown.** If the highest probability is below **0.65**, the answer is `Unknown`. The threshold was chosen on the validation set only (tested from 0.30 to 0.90, keeping at least 70% of real leaves answered) and the test set was used once.

Unknown is a confidence rule, not a sixth trained class. A plant that happens to resemble one of the five species can still receive a high probability.

## Results

### Five-species test set (before the Unknown rule)

| Species | Precision | Recall | F1 | Test photos |
|---|---|---|---|---|
| Mango | 0.9841 | 0.9688 | 0.9764 | 64 |
| Lemon | 0.9231 | 0.9730 | 0.9474 | 37 |
| Guava | 0.9048 | 0.9194 | 0.9120 | 62 |
| Jamun | 0.9565 | 0.9362 | 0.9462 | 94 |
| Pomegranate | 0.9605 | 0.9605 | 0.9605 | 76 |
| **Overall** | macro 0.9458 | macro 0.9516 | macro **0.9485** | 333 |

Validation accuracy was 96.32%, and 5-fold cross-validation on the training split gave a macro-F1 of 0.9448 ± 0.0150, so the numbers agree.

### Confusion matrix (rows = true species, columns = predicted)

| | Mango | Lemon | Guava | Jamun | Pomegranate |
|---|---|---|---|---|---|
| **Mango** | 62 | 0 | 0 | 0 | 2 |
| **Lemon** | 0 | 36 | 0 | 0 | 1 |
| **Guava** | 0 | 1 | 57 | 4 | 0 |
| **Jamun** | 1 | 1 | 4 | 88 | 0 |
| **Pomegranate** | 0 | 1 | 2 | 0 | 73 |

The most common mistake is **Guava and Jamun being mixed up** (4 Guava called Jamun, 4 Jamun called Guava). Their leaves are similar in colour and outline.

### The Unknown threshold is a trade-off

| Threshold | Real leaves answered | Accuracy on those answers |
|---|---|---|
| 0.40 | 98.2% | 95.7% |
| 0.50 | 91.3% | 98.4% |
| 0.60 | 83.5% | 98.9% |
| **0.65 (chosen)** | **77.8%** | **99.6%** |
| 0.70 | 71.8% | 99.6% |
| 0.80 | 54.7% | 99.5% |

A higher threshold makes the model more careful about wrong answers but also makes it refuse more real leaves.

## Comparison of the three models

| Model | Method | Test accuracy | Macro-F1 | Unknown handling |
|---|---|---|---|---|
| 1. Baseline (`leaf_classification.ipynb`) | Random Forest, 34 features, random 80/20 split | 90.00%\* | 0.8991\* | None |
| **2. Final (`model 2.ipynb`)** | **Random Forest, 122 features, grouped split** | **94.89%** | **0.9485** | **Threshold 0.65, rejects 95.8% of unseen plants** |
| MobileNetV2 (`mobilenet.ipynb`) | Transfer learning, 224 × 224 input | 93.39% | 0.9257 | Threshold 0.95, rejects only 40.1% of unseen plants |

\* Model 1 was trained on the archive's train folder only and tested on a different, much smaller set of 50 photos, so its scores are not directly comparable. Model 2 and MobileNetV2 share the same 333 test photos.

**Why Model 2 is our final model:** it has the highest accuracy and macro-F1, the strongest weakest-class recall (Guava 91.9%, against Mango 89.1% for MobileNetV2), and by far the best rejection of unknown plants. It also trains in minutes, while MobileNetV2 needed about 51 minutes and did not improve on it.

### The other two models

**Model 1: baseline Random Forest (`leaf_classification.ipynb`).** Uses 34 features (12 colour, 18 texture, 4 shape) and a random 80/20 split of the training folder. It scored 90.0% (45 of 50 test photos) and was weakest on Guava (recall 0.70, often mistaken for Jamun). It has no Unknown option and its random split can place near-identical photos on both sides, so its scores may be optimistic. Model 2 was built to fix these problems.

**MobileNetV2 transfer learning (`mobilenet.ipynb`).** A MobileNetV2 network pre-trained on ImageNet, trained in two phases: first with the base frozen (8 epochs), then fine-tuning its last 35 layers (10 epochs). It uses the same train/validation/test split as Model 2, photo augmentation (flips, brightness, contrast, rotation, zoom) and class weights. On the five species it reached 93.39% accuracy and 0.9257 macro-F1 (recall: Mango 89.1%, Lemon 100%, Guava 91.9%, Jamun 96.8%, Pomegranate 90.8%), but its Lemon precision was only 72.5% because other leaves were often labelled Lemon. With its Unknown threshold of 0.95 it answers 85.9% of real leaves (98.6% correct on those), yet rejects only 40.1% of other-plant photos (170 of 424); 177 were labelled Lemon. Its Unknown test photos were split at random, so the same species appear in tuning and testing, which makes this rate more favourable than Model 2's and not strictly like-for-like.

## Limitations

- The test photos come from the same archive as the training photos (same background and camera), so scores on photos from the internet or a phone may be lower. A mango leaf photographed outside the archive (`ok1.jpg`) was answered `Unknown` by Model 2, which is a safe miss but not a correct answer. MobileNetV2 also answered `Unknown` (it was 94% sure it was Lemon, just under its 0.95 cut-off), and Model 1 answered Lemon, so none of our models identified it as Mango.
- At the chosen threshold about 1 in 5 real leaves is answered `Unknown`.
- Unknown is detected from confidence only. A look-alike plant can still be accepted.
- Only five species are supported.

## How to run

The notebooks are written for **Google Colab**. No GPU is needed for Models 1 and 2; a GPU runtime is recommended for `mobilenet.ipynb`.

1. Upload the dataset archive to your Google Drive.
2. Open `notebooks/model 2.ipynb` in Colab (File → Open notebook → GitHub, then paste this repository's address).
3. In Section 2, set `ZIP_PATH` (your archive) and `PROJECT_DIR` (a Drive folder where results are saved).
4. Run all cells in order. The first feature extraction is the slowest step and is cached, so re-runs are fast.

To run locally, install the dependencies first: `pip install -r requirements.txt`.

### Predicting on a new photo

After the notebook has run (or after loading the saved model files), call:

```python
result = predict_leaf("path/to/leaf.jpg")
print(result["predicted_label"], result["max_probability"])
```

The result is a dictionary with the final label (a species or `Unknown`), the top species, its probability, the threshold used, a plain-English explanation and the probability for each species. A bar chart of the five probabilities is also shown.

### Files the notebook saves to `PROJECT_DIR`

| File | Contents |
|---|---|
| `models/random_forest_leaf_classifier.joblib` | The trained Random Forest |
| `models/inference_config.json` | Class names, feature settings and the Unknown threshold |
| `features/known_species_features_v2_cache.joblib` | Cached 122-feature table |
| `metadata/dataset_metadata.csv` | Image paths, species, health label, hashes and train/val/test assignment |
| `outputs/` | Evaluation metrics (JSON), threshold table (CSV), confusion matrix and plots |

## Possible next steps

- Test on a set of internet and phone photos to measure real-world performance.
- Train on more varied photos (backgrounds, lighting, cameras).
- Train with other species as an explicit Unknown class, or calibrate MobileNetV2's probabilities.
- Extend the system to classify healthy versus diseased leaves.

## Team

**Group No. 34**

Course project for **IDC409**.
