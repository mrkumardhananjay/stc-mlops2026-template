# Day 1 solution: Break the Model

Solution to the Day 1 guided lab of STC-MLOps2026, *Break the Model: seeing silent failures in production*, written as plain Python scripts driven by one config file and run from the terminal.

A random forest learns to predict milling machine failure on the AI4I 2020 dataset. The test data is then broken in four realistic ways, the model is **not** retrained, and two kinds of data checks are tested on every broken batch. The model never raises an error in any scenario; only the data checks can tell that something is wrong.

## Files

| File | Purpose |
|---|---|
| `config.yaml` | Every setting: data path, features, split, model, the four breaks, check thresholds |
| `get_data.py` | Downloads the dataset if missing and verifies 10,000 rows and the expected columns |
| `run_lab.py` | Trains once, applies the breaks, evaluates, runs the checks, writes `work/` |
| `src/data.py` | Loads the CSV and builds the feature table |
| `src/breaks.py` | The four faults; each returns a broken copy of the test set |
| `src/checks.py` | `range_check` (row by row) and `batch_check` (mean test plus the added spread test) |

## Run

From the repository root, after the setup in the main README:

```bash
cd solutions/day1_break_the_model
pip install -r requirements.txt
python get_data.py
python run_lab.py
```

Outputs are written to `work/`: `results.csv`, `range_check.csv` and `batch_check.txt`.

## The four breaks

| Break | Fault on the shop floor | Change applied to the test set |
|---|---|---|
| A | Torque sensor drifts | Torque multiplied by 1.15 |
| B | Firmware update changes units | Air temperature reported in °C instead of K |
| C | Tool wear counter dies | Tool wear set to 0 |
| D | Loose connection on the speed sensor | Rotational speed multiplied by a random factor in [0.75, 1.25] |

## Results

Run with Python 3.13, scikit-learn 1.9.1, pandas 3.0.5 and numpy 2.5.3. The data has 10,000 cycles with a failure rate of 3.39%, so a model that always predicts "no failure" is 96.6% accurate; recall is therefore the main measure.

| Scenario | Recall | Precision | F1 | Alarms raised | Real failures |
|---|---|---|---|---|---|
| Clean test data | 0.721 | 0.766 | 0.742 | 64 | 68 |
| A. Torque sensor +15% | 0.794 | 0.269 | 0.401 | 201 | 68 |
| B. Air temperature in °C | 0.309 | 0.840 | 0.452 | 25 | 68 |
| C. Tool wear sensor dead | 0.559 | 0.809 | 0.661 | 47 | 68 |
| D. Noisy speed sensor | 0.441 | 0.484 | 0.462 | 62 | 68 |

Model scores depend on the scikit-learn version: the same notebook in the Google Colab runtime on the same day gave a baseline recall of 0.544. The check results below depend only on the data and the split, and they were identical in both runs.

### Range check (share of rows outside the training range)

| Feature | Clean | A | B | C | D |
|---|---|---|---|---|---|
| Air temperature [K] | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| Rotational speed [rpm] | 0.000 | 0.000 | 0.000 | 0.000 | 0.079 |
| Torque [Nm] | 0.000 | 0.004 | 0.000 | 0.000 | 0.000 |
| Tool wear [min] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

B is caught at once, A is barely visible, and C is invisible, because a tool wear of 0 is a valid value for any single row.

### Batch check

| Scenario | Mean test only | Mean and spread test |
|---|---|---|
| Clean | OK | OK |
| A | Torque: mean moved by 0.59 std | same |
| B | Air temperature: mean moved by 136.79 std | same |
| C | Tool wear: mean moved by 1.69 std | same, plus tool wear spread 0.00 x training |
| D | **OK (missed)** | **Rotational speed: spread 1.53 x training** |

## The answer to "Your turn"

Break D adds noise that is correct on average, so the mean test cannot see it. The added test compares the spread of each feature in the batch with its spread in training:

```python
ratio = X_new[col].std() / X_ref[col].std()
if ratio < 0.75 or ratio > 1.33:
    alarms.append(f"{col}: spread is {ratio:.2f} x training")
```

On clean test data the ratios stay between 0.95 and 1.01, so the test raises no false alarm. On break D the rotational speed spread is 1.53 times the training spread, so the noisy sensor is caught. The same test also confirms break C, where the dead sensor has a spread of 0.

## Discussion

* **Which break hurt the most?** B: recall falls from 0.721 to 0.309, so more than half of the failures the model used to catch are now missed, while the number of alarms drops from 64 to 25 and the system looks calm. A does the opposite: alarms rise from 64 to 201 and precision falls to 0.269, flooding the maintenance team with false alarms.
* **Which is more expensive?** On a shop floor, missed failures usually cost more, because they lead to unplanned breakdowns. False alarms cost inspection time and erode trust in the alarms.
* **The lesson.** The model gives no signal when its input is wrong. Checks on the data must sit in front of the model, and they must look at whole batches, both mean and spread, not only at single rows.

## Credits

Lab design: STC-MLOps2026 Day 1 guided lab, Bennett University and University of Essex, UK.
Dataset: S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", AI4I 2020; AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0.
