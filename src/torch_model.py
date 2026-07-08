import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class TorchMLP(nn.Module):
    """
    PyTorch MLP that outputs mean and log variance.
    """
    def __init__(self, input_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        # Outputs: mean and log variance
        self.output_layer = nn.Linear(32, 2)

    def forward(self, x):
        features = self.shared(x)
        out = self.output_layer(features)
        mean = out[:, 0:1]
        log_var = out[:, 1:2]
        return mean, log_var

class TorchProbabilisticModel:
    """
    Wrapper for PyTorch MLP training and distribution prediction.
    """
    def __init__(self, input_dim):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TorchMLP(input_dim).to(self.device)
        self.loss_fn = nn.GaussianNLLLoss(eps=1e-4)

    def fit(self, X_train, y_train, X_val, y_val, feature_cols, epochs=100, batch_size=512, lr=0.001):
        # Convert data to PyTorch tensors
        X_tr = torch.tensor(X_train[feature_cols].values, dtype=torch.float32)
        y_tr = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
        X_v = torch.tensor(X_val[feature_cols].values, dtype=torch.float32).to(self.device)
        y_v = torch.tensor(y_val.values, dtype=torch.float32).unsqueeze(1).to(self.device)

        train_dataset = TensorDataset(X_tr, y_tr)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        best_loss = float("inf")
        best_weights = None
        patience = 10
        patience_counter = 0

        print("Starting PyTorch training...")
        for epoch in range(epochs):
            self.model.train()
            train_losses = []
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                mean, log_var = self.forward_pass(batch_x)
                var = torch.exp(log_var)
                
                loss = self.loss_fn(mean, batch_y, var)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_mean, val_log_var = self.forward_pass(X_v)
                val_var = torch.exp(val_log_var)
                val_loss = self.loss_fn(val_mean, y_v, val_var).item()

            epoch_train_loss = np.mean(train_losses)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {val_loss:.4f}")

            # Early stopping check
            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = self.model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}. Best Val Loss: {best_loss:.4f}")
                break

        if best_weights is not None:
            self.model.load_state_dict(best_weights)

    def forward_pass(self, x):
        mean, log_var = self.model(x)
        # Clip log_var for stability
        log_var = torch.clamp(log_var, min=-15.0, max=15.0)
        return mean, log_var

    def predict_distribution(self, X, feature_cols):
        self.model.eval()
        X_tensor = torch.tensor(X[feature_cols].values, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            mean, log_var = self.forward_pass(X_tensor)
            
            means = mean.cpu().numpy().flatten()
            log_vars = log_var.cpu().numpy().flatten()
            
            stds = np.sqrt(np.exp(log_vars))
            
        return means, stds
