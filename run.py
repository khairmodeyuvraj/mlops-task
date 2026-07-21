import argparse
import json
import logging
import os
import sys
import time
import numpy as np
import pandas as pd
import yaml


def parse_arguments():
    
    #Parse command-line arguments
    parser = argparse.ArgumentParser(description="MLOps Task0")

    parser.add_argument("--input", required=True, help="Input CSV file")
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("--output", required=True, help="Output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Log file")
    return parser.parse_args()

def setup_logging(log_file):
    
    #Configure logging
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filemode="w"
    )

def load_config(config_path):

    #Load and validate YAML configuration
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file '{config_path}' not found.")

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure.")

    required_keys = ["seed", "window", "version"]

    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing config key: {key}")

    return config

def load_dataset(csv_path):

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Input file '{csv_path}' not found.")

    if os.path.getsize(csv_path) == 0:
        raise ValueError("Input CSV is empty.")

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Remove any leading/trailing spaces from column names
    df.columns = df.columns.str.strip()

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' is missing. Columns found: {list(df.columns)}"
        )

    return df


def compute_signals(df, window):

    #Compute rolling mean and trading signal
    logging.info("Computing rolling mean...")

    df["rolling_mean"] = (
        df["close"].rolling(window=window).mean()
    )

    logging.info("Generating signal...")

    df["signal"] = (
        df["close"] > df["rolling_mean"]
    ).astype(int)

    return df


def create_success_metrics(config, df, latency_ms):

    #Create success metrics JSON
    metrics = {
        "version": config["version"],
        "rows_processed": int(len(df)),
        "metric": "signal_rate",
        "value": round(float(df["signal"].mean()), 4),
        "latency_ms": int(latency_ms),
        "seed": config["seed"],
        "status": "success"
    }

    return metrics


def create_error_metrics(version, message):
    
    #Create error metrics JSON
    return {
        "version": version,
        "status": "error",
        "error_message": message
    }


def save_metrics(metrics, output_file):
    """
    Save metrics JSON.
    """

    with open(output_file, "w") as file:
        json.dump(metrics, file, indent=4)


def main():

    args = parse_arguments()

    setup_logging(args.log_file)

    start_time = time.perf_counter()

    logging.info("========== Job Started ==========")

    try:

        logging.info("Loading configuration...")

        config = load_config(args.config)

        logging.info(
            f"Configuration Loaded: "
            f"Seed={config['seed']} "
            f"Window={config['window']} "
            f"Version={config['version']}"
        )

        np.random.seed(config["seed"])

        logging.info("Loading dataset...")

        df = load_dataset(args.input)

        logging.info(f"Rows Loaded: {len(df)}")

        df = compute_signals(
            df,
            config["window"]
        )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        metrics = create_success_metrics(
            config,
            df,
            latency_ms
        )

        save_metrics(metrics, args.output)

        logging.info("Metrics Generated Successfully")

        logging.info(metrics)

        logging.info("========== Job Completed ==========")

        print(json.dumps(metrics, indent=4))

        sys.exit(0)

    except Exception as e:

        logging.exception("Job Failed")

        version = "v1"

        try:
            if os.path.exists(args.config):
                cfg = yaml.safe_load(open(args.config))
                if isinstance(cfg, dict):
                    version = cfg.get("version", "v1")
        except Exception:
            pass

        metrics = create_error_metrics(
            version,
            str(e)
        )

        save_metrics(metrics, args.output)

        print(json.dumps(metrics, indent=4))

        sys.exit(1)

if __name__ == "__main__":
    main()