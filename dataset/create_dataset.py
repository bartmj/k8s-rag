from dataset.exporter import save_k8s_dataset
from experiments.benchmark_hnsw import prepare_k8_dataset


def run() -> None:
    chunks = prepare_k8_dataset()

    save_k8s_dataset(
        chunks=chunks,
        output_path="dataset/data/k8s_chunks.csv",
    )


if __name__ == "__main__":
    run()