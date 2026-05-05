# strategy.py

import flwr as fl
from flwr.common import FitIns
import matplotlib.pyplot as plt


class FedProxStrategy(fl.server.strategy.FedAvg):
    def __init__(self, mu=0.0, **kwargs):
        super().__init__(**kwargs)
        self.mu = mu

        # Store metrics
        self.accuracy_list = []
        self.rounds = []

    def configure_fit(self, server_round, parameters, client_manager):
        client_instructions = super().configure_fit(
            server_round, parameters, client_manager
        )

        updated = []

        for client, fit_ins in client_instructions:
            config = dict(fit_ins.config)
            config["mu"] = self.mu
            config["local_epochs"] = 2

            updated.append((client, FitIns(fit_ins.parameters, config)))

        return updated

    def aggregate_evaluate(self, server_round, results, failures):
        # Call default aggregation
        aggregated = super().aggregate_evaluate(server_round, results, failures)

        if results:
            accuracies = [res.metrics["accuracy"] for _, res in results]
            avg_acc = sum(accuracies) / len(accuracies)

            print(f"Round {server_round} Accuracy: {avg_acc:.4f}")

            self.accuracy_list.append(avg_acc)
            self.rounds.append(server_round)

        return aggregated

    def plot_results(self):
        plt.plot(self.rounds, self.accuracy_list, marker='o')
        plt.xlabel("Rounds")
        plt.ylabel("Accuracy")
        plt.title("Federated Learning Accuracy")
        plt.grid()
        plt.show()