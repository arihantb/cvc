# ==============================================================================
# 2. MODEL CREATION
# ==============================================================================

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset
from typing import List, Dict


class CriticalityPredictor(nn.Module):
    """
    Neural network for predicting criticality of grammar terminals.

    Architecture based on paper specifications:
    - Multi-layer perceptron with embedding layer
    - 5 fully connected layers (input + 3 hidden + output)
    - Sigmoid activation functions
    - Dropout for regularization
    - Geometric series for hidden layer sizing
    """

    def __init__(
        self,
        input_size: int,
        num_terminals: int,
        embedding_dim: int = 100,
        num_hidden_layers: int = 3,
        dropout_rate: float = 0.3,
    ):
        """
        Initialize the criticality prediction network.

        Args:
            input_size: Size of input feature vector (40 for concatenated I/O)
            num_terminals: Number of grammar terminals to predict criticality for
            embedding_dim: Dimension of embedding layer (100 as per paper)
            num_hidden_layers: Number of hidden layers (3 as per paper)
            dropout_rate: Dropout probability for regularization
        """
        super(CriticalityPredictor, self).__init__()

        self.input_size = input_size
        self.num_terminals = num_terminals
        self.embedding_dim = embedding_dim
        self.num_hidden_layers = num_hidden_layers

        # Embedding layer to create unique vector embeddings
        # This maps the discrete ASCII values to continuous embeddings
        self.embedding = nn.Embedding(num_embeddings=256, embedding_dim=embedding_dim)

        # Calculate hidden layer sizes using geometric series (Equation 3 from paper)
        # HLsize(n) = inputsize * (outputsize/inputsize)^(n/(Lnum+1))
        self.hidden_sizes = self._calculate_hidden_sizes()

        # Build the network layers
        layers = []

        # First layer: from embedded input to first hidden layer
        embedded_input_size = input_size * embedding_dim
        layers.append(nn.Linear(embedded_input_size, self.hidden_sizes[0]))
        layers.append(nn.Sigmoid())
        layers.append(nn.Dropout(dropout_rate))

        # Hidden layers
        for i in range(len(self.hidden_sizes) - 1):
            layers.append(nn.Linear(self.hidden_sizes[i], self.hidden_sizes[i + 1]))
            layers.append(nn.Sigmoid())
            layers.append(nn.Dropout(dropout_rate))

        # Output layer: binary classification for each terminal
        layers.append(nn.Linear(self.hidden_sizes[-1], num_terminals))
        layers.append(nn.Sigmoid())  # Sigmoid for multi-label binary classification

        self.network = nn.Sequential(*layers)

        print(f"Created CriticalityPredictor with architecture:")
        print(f"\tEmbedding: 256 -> {embedding_dim}")
        print(
            f"\tInput: {embedded_input_size} -> Hidden: {self.hidden_sizes} -> Output: {num_terminals}"
        )

    def _calculate_hidden_sizes(self) -> List[int]:
        """Calculate hidden layer sizes using geometric series from paper."""
        embedded_input_size = self.input_size * self.embedding_dim
        output_size = self.num_terminals

        hidden_sizes = []
        for n in range(1, self.num_hidden_layers + 1):
            # Formula from paper: HLsize(n) = inputsize * (outputsize/inputsize)^(n/(Lnum+1))
            ratio = (output_size / embedded_input_size) ** (
                n / (self.num_hidden_layers + 1)
            )
            size = int(embedded_input_size * ratio)
            # Ensure minimum size
            size = max(size, output_size)
            hidden_sizes.append(size)

        return hidden_sizes

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, input_size) with ASCII values

        Returns:
            Tensor of shape (batch_size, num_terminals) with criticality predictions
        """
        batch_size, seq_len = x.shape

        # Ensure input values are within embedding range [0, 255]
        # The input tensor 'x' is expected to be of type long from the dataset loader.
        x = torch.clamp(x, 0, 255)

        # Apply embedding to each element
        embedded = self.embedding(x)  # Input x must be LongTensor

        # Flatten embedded representation
        embedded_flat = embedded.view(
            batch_size, -1
        )  # Shape: (batch_size, seq_len * embedding_dim)

        # Pass through network
        output = self.network(embedded_flat)

        return output


class TimingPredictor:
    """
    Simple predictor for timing benefits of removing terminals.

    Based on paper methodology:
    - Calculate average time savings (Ag) for each terminal
    - Only consider terminals with positive time savings
    """

    def __init__(self, num_terminals: int):
        """
        Initialize timing predictor.

        Args:
            num_terminals: Number of grammar terminals
        """
        self.num_terminals = num_terminals
        self.average_time_savings = np.zeros(num_terminals)  # Ag values
        self.is_trained = False

    def train(self, timing_dataset: List[Dict]):
        """
        Train the timing predictor using timing dataset.

        Args:
            timing_dataset: List of timing examples
        """
        print("Training timing predictor...")

        # Group time differences by terminal
        terminal_times = {i: [] for i in range(self.num_terminals)}

        for sample in timing_dataset:
            terminal_idx = sample["terminal_idx"]
            time_diff = sample["time_difference"]
            terminal_times[terminal_idx].append(time_diff)

        # Calculate average time savings (Ag) for each terminal
        for terminal_idx in range(self.num_terminals):
            if terminal_times[terminal_idx]:
                self.average_time_savings[terminal_idx] = np.mean(
                    terminal_times[terminal_idx]
                )
            else:
                self.average_time_savings[terminal_idx] = 0.0

        self.is_trained = True

        # Print timing statistics
        positive_savings = self.average_time_savings > 0
        print(f"Timing predictor trained.")
        print(
            f"Terminals with positive time savings: {np.sum(positive_savings)}/{self.num_terminals}"
        )
        print(
            f"Average time savings range: [{np.min(self.average_time_savings):.3f}, {np.max(self.average_time_savings):.3f}]"
        )

    def get_beneficial_terminals(self, top_k: int = -1) -> List[int]:
        """
        Get terminals that provide the most time savings.

        Args:
            top_k: Number of top terminals to return

        Returns:
            List of terminal indices sorted by time savings (descending)
        """
        if not self.is_trained:
            raise ValueError("Timing predictor must be trained first.")

        # Only consider terminals with positive time savings
        positive_mask = self.average_time_savings > 0

        if not np.any(positive_mask):
            return []

        # Get indices sorted by time savings (descending)
        sorted_indices = np.argsort(self.average_time_savings)[::-1]

        # Filter to only positive savings and take top_k
        beneficial = [
            idx for idx in sorted_indices if self.average_time_savings[idx] > 0
        ]

        return beneficial[:top_k]


# PyTorch Dataset class for training
class GRTDataset(Dataset):
    """PyTorch Dataset wrapper for GRT training data."""

    def __init__(
        self,
        data: List[Dict],
        feature_key: str = "features",
        label_key: str = "criticality_labels",
    ):
        """
        Initialize dataset.

        Args:
            data: List of data dictionaries
            feature_key: Key for input features
            label_key: Key for labels
        """
        self.data = data
        self.feature_key = feature_key
        self.label_key = label_key

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        # Features are ASCII values (integers) used as indices for the embedding layer.
        # They should be of type long.
        features = torch.tensor(sample[self.feature_key], dtype=torch.long)
        # Labels are probabilities (0.0 or 1.0), so float32 is correct for BCELoss.
        labels = torch.tensor(sample[self.label_key], dtype=torch.float32)
        return features, labels
