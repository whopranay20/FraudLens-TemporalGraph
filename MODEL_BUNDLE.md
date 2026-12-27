# Model handover

The PDF asks for saved model artefacts and also excludes large model artefacts and datasets from source control. Checkpoints are therefore distributed as a separate private GitHub release asset named fraudlens-model-bundle-v1.zip. The source repository contains the model manifest, metrics and the packaging code.

## Restore

1. Download the bundle from the v1.0.0 release in this repository.
2. From the repository root, verify the downloaded file with the command below. Compare its SHA-256 with reports/benchmarks/model_bundle.json.
3. Extract the bundle into the repository root. It creates the three expected directories under artifacts/.
4. Obtain the three Elliptic CSVs separately and place them in data/ as described in README.md.

    python -m scripts.package_models --verify fraudlens-model-bundle-v1.zip
    python -m zipfile -e fraudlens-model-bundle-v1.zip .

The bundle contains 35 checkpoints, their score arrays and three results files. It excludes the dataset and the large transaction-level prediction export. The API requires the local dataset and restored artefacts. The full prediction export can be regenerated using the portfolio configuration.

## Verify restored runs

    python -m scripts.verify_results --data data --run artifacts/final_tabular artifacts/final_verification artifacts/portfolio/advanced --example --attention --unseen

To produce a new bundle from locally trained runs, choose a fresh output path.

    python -m scripts.package_models --runs artifacts/final_tabular artifacts/final_verification artifacts/portfolio/advanced --output fraudlens-model-bundle-new.zip

The model manifest records checkpoint fingerprints, feature schemas, splits, seeds, configurations and package versions. The dataset fingerprint identifies the supplied files and does not establish an official release date.
