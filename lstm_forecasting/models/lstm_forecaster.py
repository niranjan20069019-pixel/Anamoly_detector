# lstm_forecaster.py
import torch
import torch.nn as nn

class PyTorchLSTMForecaster(nn.Module):
    def __init__(self, num_features, seq_len, horizon, hidden_dim=128, num_layers=2, dropout=0.2):
        super(PyTorchLSTMForecaster, self).__init__()
        self.seq_len = seq_len
        self.horizon = horizon
        self.num_features = num_features
        
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.fc = nn.Linear(hidden_dim, horizon * num_features)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, num_features]
        out, _ = self.lstm(x)
        # Use final LSTM hidden state
        out = out[:, -1, :]
        prediction = self.fc(out)
        # Reshape to [batch_size, horizon, num_features]
        prediction = prediction.view(-1, self.horizon, self.num_features)
        return prediction
