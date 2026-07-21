# ML/MLOps Engineering Internship

## Overview

This project implements a simple MLOps-style batch processing pipeline.

## Features

- Loads configuration from YAML
- Validates the input dataset
- Computes rolling mean on the `close` price
- Generates trading signals
- Produces `metrics.json`
- Produces `run.log`
- Dockerized for reproducible execution

## Requirements

- Python 3.9+
- Docker

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run Locally

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Run with Docker

Build the image:

```bash
docker build -t mlops-task .
```

Run the container:

```bash
docker run --rm mlops-task
```

## Output

- `metrics.json`
- `run.log`