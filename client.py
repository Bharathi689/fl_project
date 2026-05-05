# client.py

import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from models.cnn_lstm import CNNLSTM
from opacus import PrivacyEngine


class IoTClient(fl.client.NumPyClient):
    def __init__(self, cid, features, labels):
        self.cid = cid

        self.model = CNNLSTM(input_dim=features.shape[1], num_classes=2)

        X = torch.FloatTensor(features.copy()).unsqueeze(1)
        y = torch.LongTensor(labels)

        dataset = TensorDataset(X, y)
        self.loader = DataLoader(dataset, batch_size=16, shuffle=True)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        self.privacy_engine = PrivacyEngine()
        self.model, self.optimizer, self.loader = self.privacy_engine.make_private(
            module=self.model,
            optimizer=self.optimizer,
            data_loader=self.loader,
            noise_multiplier=1.0,
            max_grad_norm=1.0,
        )

    def get_parameters(self, config):
        return [v.detach().cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()

        mu = config.get("mu", 0.0)
        global_params = [p.clone().detach() for p in self.model.parameters()]

        for _ in range(config.get("local_epochs", 2)):
            for x, y in self.loader:
                self.optimizer.zero_grad()
                out = self.model(x)
                loss = self.criterion(out, y)

                if mu > 0:
                    prox = 0.0
                    for w, w_t in zip(self.model.parameters(), global_params):
                        prox += ((w - w_t).norm(2)) ** 2
                    loss += (mu / 2) * prox

                loss.backward()
                self.optimizer.step()

        return self.get_parameters({}), len(self.loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()

        correct, total = 0, 0
        with torch.no_grad():
            for x, y in self.loader:
                pred = self.model(x).argmax(1)
                correct += (pred == y).sum().item()
                total += len(y)

        return 0.0, total, {"accuracy": correct / total}