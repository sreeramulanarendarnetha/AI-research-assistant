"""
Prepares a labelled text dataset for the TensorFlow domain classifier.

Expects a CSV at `data/dataset/domains.csv` with columns: text,label
If the file does not exist, a small bootstrap dataset covering common tech
domains is generated so the pipeline is runnable end-to-end out of the box.
Replace/extend this with real labelled data (research abstracts, doc
excerpts, etc.) for production-quality classification.
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

from config.settings import settings

DEFAULT_CATEGORIES = [
    "Artificial Intelligence",
    "Cyber Security",
    "Cloud Computing",
    "Robotics",
    "Data Engineering",
    "Software Architecture",
]

# Minimal bootstrap examples per category — swap in real data for production use.
_BOOTSTRAP_SAMPLES = {
    "Artificial Intelligence": [
        "This paper introduces a novel deep learning architecture for natural language understanding.",
        "We propose a reinforcement learning agent that learns optimal policies through trial and error.",
        "Our transformer-based model achieves state-of-the-art results on the benchmark dataset.",
        "The neural network was trained using backpropagation and gradient descent optimization.",
    ],
    "Cyber Security": [
        "This report analyzes vulnerabilities in enterprise network infrastructure and proposes mitigations.",
        "We present a framework for detecting intrusion attempts using anomaly-based analysis.",
        "The paper discusses zero-day exploits and responsible disclosure practices.",
        "Encryption protocols and key management strategies are evaluated for cloud environments.",
    ],
    "Cloud Computing": [
        "This whitepaper describes a scalable microservices architecture deployed on Kubernetes.",
        "We evaluate cost optimization strategies across multiple cloud service providers.",
        "The document outlines a serverless computing model for elastic workload scaling.",
        "Container orchestration and auto-scaling policies are discussed in detail.",
    ],
    "Robotics": [
        "This paper presents a path-planning algorithm for autonomous mobile robots.",
        "We describe a robotic arm control system using inverse kinematics.",
        "The study evaluates sensor fusion techniques for obstacle avoidance in drones.",
        "Actuator design and motor control loops are analyzed for legged robots.",
    ],
    "Data Engineering": [
        "This document describes an ETL pipeline for processing large-scale streaming data.",
        "We discuss schema design and partitioning strategies for distributed data warehouses.",
        "The paper covers data quality validation and lineage tracking in modern pipelines.",
        "Batch and stream processing frameworks are compared for throughput and latency.",
    ],
    "Software Architecture": [
        "This report outlines design patterns for building maintainable enterprise applications.",
        "We propose an event-driven architecture for decoupled service communication.",
        "The document discusses trade-offs between monolithic and microservice designs.",
        "API versioning and backward compatibility strategies are presented.",
    ],
}


def _bootstrap_dataframe() -> pd.DataFrame:
    rows = []
    for label, samples in _BOOTSTRAP_SAMPLES.items():
        for text in samples:
            rows.append({"text": text, "label": label})
    return pd.DataFrame(rows)


def load_dataset() -> pd.DataFrame:
    """Load the training dataset from CSV, or fall back to a bootstrap sample."""
    csv_path = os.path.join(settings.dataset_dir, "domains.csv")
    os.makedirs(settings.dataset_dir, exist_ok=True)

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if not {"text", "label"}.issubset(df.columns):
            raise ValueError("domains.csv must contain 'text' and 'label' columns")
        return df

    df = _bootstrap_dataframe()
    df.to_csv(csv_path, index=False)
    return df


def split_dataset(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split. Falls back to a non-stratified split for
    tiny datasets where a class has fewer members than folds require."""
    try:
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df["label"]
        )
    except ValueError:
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)
    return train_df, test_df


def get_label_list(df: pd.DataFrame):
    return sorted(df["label"].unique().tolist())
