"""Models used in the competition."""
from __future__ import annotations
import math
import torch
from torch import nn

class PersistenceModel(nn.Module):
    """Repeat the most recently observed SST map for each forecast day."""
    def __init__(self, forecast_days: int = 3):
        super().__init__(); self.forecast_days = forecast_days
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4: raise ValueError("Expected x with shape (batch, time, latitude, longitude)")
        return x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)

class SmallCNN(nn.Module):
    """Compact spatial model that predicts corrections to persistence."""
    def __init__(self, hidden_channels=32, forecast_days=3, input_mean=0.0, input_std=1.0):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.forecast_days, self.hidden_channels = forecast_days, hidden_channels
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.network = nn.Sequential(
            nn.Conv2d(14, hidden_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden_channels, forecast_days, 1),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 14: raise ValueError("Expected x with shape (batch, 14, latitude, longitude)")
        correction = self.network((x - self.input_mean) / self.input_std) * self.input_std
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction

class LSTMModel(nn.Module):
    """LSTM over flattened daily maps that predicts corrections to persistence."""
    def __init__(self, hidden_size=32, forecast_days=3, grid_shape=(12, 14), input_mean=0.0, input_std=1.0):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.forecast_days, self.grid_shape = forecast_days, grid_shape
        cells = grid_shape[0] * grid_shape[1]
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.lstm = nn.LSTM(input_size=cells, hidden_size=hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, forecast_days * cells)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = ((x - self.input_mean) / self.input_std).flatten(start_dim=2)   # (batch, 14, 168)
        _, (final_hidden, _) = self.lstm(sequence)                                  # final_hidden[-1]: (batch, hidden_size)
        correction = self.readout(final_hidden[-1]).reshape(x.shape[0], self.forecast_days, *self.grid_shape) * self.input_std
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction   
        
class LSTM_CNN(nn.Module):
    def __init__(self, hidden_size=32, num_layers=1, forecast_days=3, grid_shape=(12,14), input_mean=0.0, input_std=1.0):
        super(LSTM_CNN, self).__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.forecast_days, self.grid_shape = forecast_days, grid_shape
        cells = grid_shape[0] * grid_shape[1]
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.lstm = nn.LSTM(input_size=cells, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=hidden_size, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            #flatten
            nn.Flatten(),
            nn.LazyLinear(out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=forecast_days * cells)
        )

    def forward(self, x):
        out, _ = self.lstm(((x - self.input_mean) / self.input_std).flatten(start_dim=2))
        out = out.permute(0, 2, 1)
        out = self.cnn(out)
        out = out.reshape(x.shape[0], self.forecast_days, *self.grid_shape)
        return x[:, -1:, :, :] + out * self.input_std

class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        self.conv = nn.Conv1d(in_channels=in_ch, out_channels=out_ch, kernel_size=kernel_size, padding = 0, dilation=dilation)
        self.left_pad = dilation * (kernel_size - 1)
    def forward(self, x):
        x_padded = torch.nn.functional.pad(x, (self.left_pad, 0))   # pad the past side only, so no day sees later days
        return self.conv(x_padded)
    
class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        self.main_path = nn.Sequential(CausalConv1d(in_channels, out_channels, kernel_size, dilation), 
                                    nn.ReLU(),
                                    nn.Dropout(dropout),)
        self.shortcut = (nn.Identity() if in_channels == out_channels
                         else nn.Conv1d(in_channels, out_channels, kernel_size=1))
    def forward(self, x):
        main_path = self.main_path(x)
        shortcut = self.shortcut(x)
        return main_path + shortcut
        
class TCNModel(nn.Module):
    """Temporal convolutional network over flattened daily maps that predicts corrections to persistence."""
    def __init__(self, grid_shape=(12, 14), hidden_channels=32, forecast_days=3, kernel_size=3, dilations=(1, 2, 4), dropout=0.1, input_mean=0.0, input_std=1.0):
        super(TCNModel, self).__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.grid_shape = grid_shape
        self.hidden_channels = hidden_channels
        self.forecast_days = forecast_days
        self.kernel_size = kernel_size
        self.dilations = dilations
        self.dropout = dropout
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))

        cells_per_map = self.grid_shape[0] * self.grid_shape[1] #168
        blocks = []
        in_channels = cells_per_map

        for dilation in self.dilations:
            blocks.append(
                TemporalBlock(in_channels, hidden_channels, kernel_size, dilation, dropout
                )
            )
            in_channels = hidden_channels

        self.network = nn.Sequential(*blocks)
        self.readout = nn.Linear(hidden_channels, forecast_days * cells_per_map,) #32 --> 504
    
    def forward(self, x):
        sequence = ((x - self.input_mean)/(self.input_std)).flatten(start_dim=2)   # (batch, 14, 168)
        sequence = sequence.permute(0, 2, 1)                                        # (batch, 168, 14): Conv1d expects (batch, channels, time)
        features = self.network(sequence)                                           # (batch, hidden_channels, 14)
        summary = features[:, :, -1]                                                # last day: (batch, hidden_channels)
        correction = self.readout(summary).reshape(x.shape[0], self.forecast_days, *self.grid_shape) * self.input_std
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction                                             # (batch, 3, 12, 14) in Celsius

# Positional Encoding for Transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=64):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)  # tensor to hold position values
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # tensor for position of each token
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # scaling for functions
        pe[:, 0::2] = torch.sin(position * div_term)  # sin functions for even dimensions
        pe[:, 1::2] = torch.cos(position * div_term)  # cosine functions for odd dimensions
        pe = pe.unsqueeze(0)  # (1, max_len, d_model): batch first, to match the rest of the repo
        self.register_buffer('pe', pe)  # store as part of model state but not a parameter
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]  # add one position vector per day: x is (batch, days, d_model)
        return self.dropout(x)  # add some dropout for regularization

# Model definition using Transformer
class TransformerModel(nn.Module):
    """Transformer encoder over flattened daily maps that predicts corrections to persistence."""
    def __init__(self, grid_shape=(12, 14), d_model=64, nhead=4, num_layers=4, forecast_days=3, input_mean=0.0, input_std=1.0, dropout=0.05):
        super(TransformerModel, self).__init__()
        self.grid_shape, self.forecast_days = grid_shape, forecast_days
        cells_per_map = grid_shape[0] * grid_shape[1]  # 168
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))

        self.encoder = nn.Linear(cells_per_map, d_model)  # project each day's 168 values into the embedding space
        self.pos_encoder = PositionalEncoding(d_model, dropout)  # add positional encoding
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True)  # defining attention and FF network block
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)  # a stack of encoder blocks
        self.output_layer = nn.Linear(d_model, forecast_days * cells_per_map)  # 3 corrections maps: d_model --> 504

    def forward(self, x):
        sequence = ((x - self.input_mean)/(self.input_std)).flatten(start_dim=2)  # (batch, 14, 168)
        sequence = self.encoder(sequence)  # (batch, 14, d_model)
        sequence = self.pos_encoder(sequence)
        sequence = self.transformer_encoder(sequence)  # (batch, 14, d_model)
        summary = sequence[:, -1, :]  # last day, which has attended to all 14 days: (batch, d_model)
        correction = self.output_layer(summary).reshape(x.shape[0], self.forecast_days, *self.grid_shape) * self.input_std
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction  # (batch, 3, 12, 14) in Celsius

class TransformerARModel(nn.Module):
    """Transformer encoder that predicts the next daily map, then feeds each prediction back in for the following day."""
    def __init__(self, grid_shape=(12, 14), d_model=64, nhead=4, num_layers=4, forecast_days=3, input_mean=0.0, input_std=1.0, dropout=0.05, predict_change=False):
        super(TransformerARModel, self).__init__()
        self.grid_shape, self.forecast_days = grid_shape, forecast_days
        self.predict_change = predict_change  # False: each step predicts the next map directly; True: it predicts the change from the latest map
        cells_per_map = grid_shape[0] * grid_shape[1]  # 168
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))

        self.encoder = nn.Linear(cells_per_map, d_model)  # project each day's 168 values into the embedding space
        self.pos_encoder = PositionalEncoding(d_model, dropout)  # add positional encoding
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True)  # defining attention and FF network block
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)  # a stack of encoder blocks
        self.output_layer = nn.Linear(d_model, cells_per_map)  # one map per step: d_model --> 168
        if predict_change:   # start at "no change" (persistence) so untrained steps don't add random changes that compound over the 3 days
            nn.init.zeros_(self.output_layer.weight); nn.init.zeros_(self.output_layer.bias)

    def next_day(self, sequence):
        """Predict the next normalized map from a (batch, days, 168) window of normalized maps."""
        features = self.transformer_encoder(self.pos_encoder(self.encoder(sequence)))  # (batch, days, d_model)
        step = self.output_layer(features[:, -1, :])  # (batch, 168)
        return sequence[:, -1, :] + step if self.predict_change else step

    def forward(self, x):
        window = ((x - self.input_mean)/(self.input_std)).flatten(start_dim=2)  # (batch, 14, 168), normalized
        forecasts = []
        for _ in range(self.forecast_days):
            next_map = self.next_day(window)  # (batch, 168)
            forecasts.append(next_map)
            window = torch.cat([window[:, 1:, :], next_map.unsqueeze(1)], dim=1)  # slide: drop the oldest day, append the forecast
        forecast = torch.stack(forecasts, dim=1)  # (batch, 3, 168), normalized
        return (forecast * self.input_std + self.input_mean).reshape(x.shape[0], self.forecast_days, *self.grid_shape)  # (batch, 3, 12, 14) in Celsius

def build_model(model_type: str, *, hidden_channels=32, input_mean=0.0, input_std=1.0, kernel_size=3, dilations=(1, 2, 4), dropout=0.1) -> nn.Module:
    if model_type == "persistence": return PersistenceModel()
    if model_type == "small_cnn":
        return SmallCNN(hidden_channels=hidden_channels, input_mean=input_mean, input_std=input_std)
    if model_type == "lstm":
        return LSTMModel(hidden_size=hidden_channels, input_mean=input_mean, input_std=input_std)
    if model_type == "cnn-lstm":
        return LSTM_CNN(hidden_size=hidden_channels, input_mean=input_mean, input_std=input_std)
    if model_type == "tcn":
        return TCNModel(grid_shape=(12,14), hidden_channels=hidden_channels, kernel_size=kernel_size, dilations=tuple(dilations), dropout=dropout, input_mean=input_mean, input_std=input_std)
    if model_type == "transformer":
        return TransformerModel(d_model=hidden_channels, input_mean=input_mean, input_std=input_std)
    if model_type == "transformer_ar":          # each step predicts the next map directly
        return TransformerARModel(d_model=hidden_channels, input_mean=input_mean, input_std=input_std)
    if model_type == "transformer_ar_change":   # each step predicts the change from the latest map
        return TransformerARModel(d_model=hidden_channels, input_mean=input_mean, input_std=input_std, predict_change=True)
    raise ValueError(f"Unknown model type: {model_type}")