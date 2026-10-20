"""Models used in the competition."""
from __future__ import annotations
import torch
from torch import nn
import math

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
        self.readout = nn.Linear(hidden_channels, forecast_days * cells_per_map,)   #32 --> 504
    def forward(self, x):
        sequence = ((x - self.input_mean)/(self.input_std)).flatten(start_dim=2)    # (batch, 14, 168)
        sequence = sequence.permute(0, 2, 1)                                        # (batch, 168, 14): Conv1d expects (batch, channels, time)
        features = self.network(sequence)                                           # (batch, hidden_channels, 14)
        summary = features[:, :, -1]                                                # last day: (batch, hidden_channels)
        correction = self.readout(summary).reshape(x.shape[0], self.forecast_days, *self.grid_shape) * self.input_std
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction                                             # (batch, 3, 12, 14) in Celsius

class SpatialTCN(nn.Module):
    """(2+1)D model: a per-day Conv2d encoder, a causal TCN shared by every grid cell, and a Conv2d head that predicts corrections to persistence."""
    def __init__(self, grid_shape=(12, 14), hidden_channels=32, forecast_days=3, kernel_size=2, dilations=(1, 2, 4, 8),
                 dropout=0.1, mask=None, input_mean=0.0, input_std=1.0):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.forecast_days = forecast_days
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.register_buffer("land_mask", torch.ones(grid_shape) if mask is None else torch.as_tensor(mask, dtype=torch.float32))
        self.encoder = nn.Sequential(
            nn.Conv2d(2, hidden_channels, 3, padding=1), nn.ReLU(),                          # SST + land/ocean channel
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1), nn.ReLU())
        self.temporal = nn.Sequential(*[TemporalBlock(hidden_channels, hidden_channels, kernel_size, d, dropout)
                                        for d in dilations])
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden_channels, forecast_days, 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)              # start exactly at persistence

    def forward(self, x):
        b, t, h, w = x.shape
        z = ((x - self.input_mean) / self.input_std).reshape(b * t, 1, h, w)                  # every day is its own image
        z = torch.cat([z, self.land_mask.expand(b * t, 1, h, w)], dim=1)                       # (b*t, 2, h, w)
        z = self.encoder(z)                                                                     # (b*t, C, h, w)
        c = z.shape[1]
        z = z.reshape(b, t, c, h, w).permute(0, 3, 4, 2, 1).reshape(b * h * w, c, t)           # every cell is its own sequence
        z = self.temporal(z)[:, :, -1]                                                          # last day: (b*h*w, C)
        z = z.reshape(b, h, w, c).permute(0, 3, 1, 2)                                           # back to a map: (b, C, h, w)
        correction = self.head(z) * self.input_std                                              # (b, 3, h, w)
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction

class PositionalEncoding(nn.Module):
    """Adds fixed sine/cosine waves so the encoder knows which day each token is (slides 10-12)."""
    def __init__(self, d_model, max_len=14):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)                                         # (14, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))    # (d_model/2,)
        pe = torch.zeros(max_len, d_model)                                                    # (14, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)                                          # even features
        pe[:, 1::2] = torch.cos(position * div_term)                                          # odd features
        self.register_buffer("pe", pe)                                                        # saved with the model, not trained
    def forward(self, x):                                                                     # x: (batch, 14, d_model)
        return x + self.pe[: x.shape[1]]                                                      # broadcasts over batch

class TransformerModel(nn.Module):
    """Encoder-only Transformer over the 14 daily maps that predicts corrections to persistence."""
    def __init__(self, grid_shape=(12, 14), hidden_channels=64, forecast_days=3, nhead=4, num_layers=2,
                 dim_feedforward=128, dropout=0.1, input_mean=0.0, input_std=1.0):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        if hidden_channels % nhead != 0: raise ValueError("hidden_channels (d_model) must be divisible by nhead")
        self.grid_shape, self.forecast_days = grid_shape, forecast_days
        cells = grid_shape[0] * grid_shape[1]                                                 # 168
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))

        self.input_proj = nn.Linear(cells, hidden_channels)                                   # token embedding: 168 -> d_model
        self.positional_encoding = PositionalEncoding(hidden_channels)
        layer = nn.TransformerEncoderLayer(d_model=hidden_channels, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, norm=nn.LayerNorm(hidden_channels),
                                             enable_nested_tensor=False)
        self.readout = nn.Linear(hidden_channels, forecast_days * cells)                     # d_model -> 504
        nn.init.zeros_(self.readout.weight); nn.init.zeros_(self.readout.bias)               # start exactly at persistence

    def forward(self, x):
        sequence = ((x - self.input_mean) / self.input_std).flatten(start_dim=2)             # (batch, 14, 168)
        tokens = self.positional_encoding(self.input_proj(sequence))                         # (batch, 14, d_model)
        encoded = self.encoder(tokens)                                                       # (batch, 14, d_model)
        summary = encoded[:, -1, :]                                                          # day 14 token: (batch, d_model)
        correction = self.readout(summary).reshape(x.shape[0], self.forecast_days, *self.grid_shape) * self.input_std
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction                                                      # (batch, 3, 12, 14)

def build_model(model_type: str, *, hidden_channels=32, input_mean=0.0, input_std=1.0, kernel_size=3, dilations=(1, 2, 4), dropout=0.1,
                nhead=4, num_layers=2, dim_feedforward=128, mask=None) -> nn.Module:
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
        return TransformerModel(grid_shape=(12, 14), hidden_channels=hidden_channels, nhead=nhead, num_layers=num_layers,
                                dim_feedforward=dim_feedforward, dropout=dropout, input_mean=input_mean, input_std=input_std)
    if model_type == "spatial_tcn":
        return SpatialTCN(grid_shape=(12, 14), hidden_channels=hidden_channels, kernel_size=kernel_size,
                          dilations=tuple(dilations), dropout=dropout, mask=mask, input_mean=input_mean, input_std=input_std)
    raise ValueError(f"Unknown model type: {model_type}")

def build_model_from_config(model_type, model_cfg, *, input_mean=0.0, input_std=1.0, mask=None) -> nn.Module:
    """Build a model from the `model:` section of a config (or a checkpoint's model_config)."""
    return build_model(
        model_type,
        hidden_channels=int(model_cfg.get("hidden_channels", 32)),
        kernel_size=int(model_cfg.get("kernel_size", 3)),
        dilations=tuple(int(d) for d in model_cfg.get("dilations", (1, 2, 4))),
        dropout=float(model_cfg.get("dropout", 0.1)),
        nhead=int(model_cfg.get("nhead", 4)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        dim_feedforward=int(model_cfg.get("dim_feedforward", 128)),
        input_mean=input_mean, input_std=input_std,
        mask=mask,
    )
