# Command-Line Interface

The CLI provides a central way to run the project using Python's
argparse library.

## Milestone 1 Commands

- `prepare` loads, cleans and splits the dataset.
- `analyze` generates EDA tables and plots.
- `train` runs the Ridge and Logistic Regression baselines.
- `cluster` runs K-Means and displays clustering metrics.
- `compare` displays available saved baseline results.

## Input Validation

The example booking in `examples/booking.json` contains the
18 required input features and is checked by the shared validator.

## Testing

Seven CLI tests and two EDA tests passed. The CLI tests cover
command recognition, example validation and classification
result-saving requests.

## Remaining Work

Full prediction, tuning and other advanced commands are planned
for Milestone 2.


## Individual Contribution — Hala Mostafa ElTaweel

- Implemented EDA tables, plots and quality checks.
- Developed the CLI using argparse.
- Connected preparation, analysis and baseline commands.
- Added the example booking JSON.
- Implemented CLI and EDA tests.
- Prepared the EDA and application report sections.

### Commit Evidence

| Commit | Contribution |
|---|---|
| `9b0e0a8` | Implemented Milestone 1 CLI and EDA |
| `6e3224c` | Connected Logistic Regression to CLI |
| `1c85ef1` | Tested classification result-saving logic |