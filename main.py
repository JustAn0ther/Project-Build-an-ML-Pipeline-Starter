import json

import mlflow
import tempfile
import os
import wandb
import hydra
from omegaconf import DictConfig

_steps = [
    "download",
    "basic_cleaning",
    "data_check",
    "data_split",
    "train_random_forest",
    # NOTE: We do not include this in the steps so it is not run by mistake.
    # You first need to promote a model export to "prod" before you can run this,
    # then you need to run this step explicitly
#    "test_regression_model"
]


# This automatically reads in the configuration
@hydra.main(version_base=None, config_name='config', config_path='.')
def go(config: DictConfig):

    # Setup the wandb experiment. All runs will be grouped under this name
    os.environ["WANDB_PROJECT"] = config["main"]["project_name"]
    os.environ["WANDB_RUN_GROUP"] = config["main"]["experiment_name"]

    # Steps to execute
    steps_par = config['main']['steps']
    active_steps = steps_par.split(",") if steps_par != "all" else _steps

    # Move to a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:

        etl = config["etl"]

        if "download" in active_steps:
            # Download the raw dataset and upload it to W&B
            _ = mlflow.run(
                f"{config['main']['components_repository']}/get_data",
                "main",
                env_manager="conda",
                parameters={
                    "sample": etl["sample"],
                    "artifact_name": etl["raw_artifact"],
                    "artifact_type": etl["raw_type"],
                    "artifact_description": etl["raw_description"],
                },
            )

        if "basic_cleaning" in active_steps:
            # Remove price outliers and convert review dates
            _ = mlflow.run(
                "src/basic_cleaning",
                "main",
                env_manager="conda",
                parameters={
                    "input_artifact": etl["cleaning_input"],
                    "output_artifact": etl["clean_artifact"],
                    "output_type": etl["clean_type"],
                    "output_description": etl["clean_description"],
                    "min_price": etl["min_price"],
                    "max_price": etl["max_price"],
                },
            )

        if "data_check" in active_steps:
            # Validate the cleaned dataset against the reference dataset
            _ = mlflow.run(
                "src/data_check",
                "main",
                env_manager="conda",
                parameters={
                    "csv": config["data_check"]["csv"],
                    "ref": config["data_check"]["ref"],
                    "kl_threshold": config["data_check"]["kl_threshold"],
                    "min_price": etl["min_price"],
                    "max_price": etl["max_price"],
                },
            )

        if "data_split" in active_steps:
            # Split the cleaned dataset into training/validation and testing data
            _ = mlflow.run(
                f"{config['main']['components_repository']}/train_val_test_split",
                "main",
                env_manager="conda",
                parameters={
                    "input": config["data_check"]["csv"],
                    "test_size": config["modeling"]["test_size"],
                    "random_seed": config["modeling"]["random_seed"],
                    "stratify_by": config["modeling"]["stratify_by"],
                },
            )

        if "train_random_forest" in active_steps:

            # NOTE: we need to serialize the random forest configuration into JSON
            rf_config = os.path.abspath("rf_config.json")
            with open(rf_config, "w+") as fp:
                json.dump(dict(config["modeling"]["random_forest"].items()), fp)  # DO NOT TOUCH

            # NOTE: use the rf_config we just created as the rf_config parameter for the train_random_forest
            # step

            # Train and export the Random Forest model
            _ = mlflow.run(
                "src/train_random_forest",
                "main",
                env_manager="conda",
                parameters={
                    "trainval_artifact": config["modeling"]["trainval_artifact"],
                    "val_size": config["modeling"]["val_size"],
                    "random_seed": config["modeling"]["random_seed"],
                    "stratify_by": config["modeling"]["stratify_by"],
                    "rf_config": rf_config,
                    "max_tfidf_features": config["modeling"]["max_tfidf_features"],
                    "output_artifact": config["modeling"]["model_artifact"],
                },
            )

        if "test_regression_model" in active_steps:
            # Evaluate the production model against the reserved test dataset
            _ = mlflow.run(
                f"{config['main']['components_repository']}/test_regression_model",
                "main",
                env_manager="conda",
                parameters={
                    "mlflow_model": config["testing"]["mlflow_model"],
                    "test_dataset": config["testing"]["test_dataset"],
                },
            )


if __name__ == "__main__":
    go()
