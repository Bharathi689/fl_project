# main.py

import flwr as fl
from data.partition import load_toniot, dirichlet_partition
from client import IoTClient
from strategy import FedProxStrategy

partitions = None


def client_fn(cid: str):
    features, labels = partitions[int(cid)]
    return IoTClient(int(cid), features, labels).to_client()


if __name__ == "__main__":
    print("Loading dataset...")
    features, labels = load_toniot("data/TON_IoT.csv")

    print("Partitioning dataset...")
    partitions = dirichlet_partition(features, labels, num_clients=5, alpha=0.5)

    print("Initializing strategy...")
    strategy = FedProxStrategy(
        mu=0.01,
        fraction_fit=1.0,
        min_fit_clients=5,
        min_available_clients=5,
    )

    print("Starting simulation...\n")

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=5,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
        ray_init_args={"num_cpus": 2, "include_dashboard": False},
    )

    print("\nSimulation completed!")
# After simulation
strategy.plot_results()