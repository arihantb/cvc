# ==============================================================================
# 3. MODEL TRAINING
# ==============================================================================

import torch
import torch.nn as nn
import torch.optim as optim

from grt.model_creation import CriticalityPredictor, GRTDataset, TimingPredictor
from torch.utils.data import DataLoader
from typing import List, Dict, Optional


class GRTTrainer:
    """
    Trainer class for Grammar Reduction Tool (GRT).

    Handles training of criticality prediction model and timing predictor.
    """

    def __init__(
        self,
        criticality_model: CriticalityPredictor,
        timing_predictor: TimingPredictor,
        device: str = "",
    ):
        """
        Initialize trainer.

        Args:
            criticality_model: Neural network for criticality prediction
            timing_predictor: Timing benefits predictor
            device: Device to use for training ('cuda' or 'cpu')
        """
        self.criticality_model = criticality_model
        self.timing_predictor = timing_predictor
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Move model to device
        self.criticality_model.to(self.device)

        print(f"GRT Trainer initialized on device: {self.device}")

    def train_criticality_model(
        self,
        train_dataset: List[Dict],
        val_dataset: Optional[List[Dict]] = None,
        epochs: int = 15,
        batch_size: int = 200,
        learning_rate: float = 0.001,
        print_interval: int = 100,
    ):
        """
        Train the criticality prediction model.

        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset (optional)
            epochs: Number of training epochs (15 as per paper)
            batch_size: Training batch size (200 as per paper)
            learning_rate: Learning rate for Adam optimizer
            print_interval: How often to print training progress
        """
        print(
            f"Training criticality model for {epochs} epochs with batch size {batch_size}..."
        )

        # Create PyTorch datasets and dataloaders
        train_torch_dataset = GRTDataset(train_dataset)
        train_loader = DataLoader(
            train_torch_dataset, batch_size=batch_size, shuffle=True
        )

        if val_dataset is not None:
            val_torch_dataset = GRTDataset(val_dataset)
            self.val_loader = DataLoader(
                val_torch_dataset, batch_size=batch_size, shuffle=False
            )

        # Setup optimizer and loss function
        # Adam optimizer and binary cross-entropy loss (as per paper)
        optimizer = optim.Adam(self.criticality_model.parameters(), lr=learning_rate)
        criterion = nn.BCELoss()  # Binary cross-entropy for multi-label classification

        # Training history
        train_losses = []
        val_losses = []

        # Training loop
        for epoch in range(epochs):
            self.criticality_model.train()
            epoch_train_loss = 0.0
            num_batches = 0

            for batch_idx, (features, labels) in enumerate(train_loader):
                features, labels = features.to(self.device), labels.to(self.device)

                # Zero gradients
                optimizer.zero_grad()

                # Forward pass
                predictions = self.criticality_model(features)
                loss = criterion(predictions, labels)

                # Backward pass
                loss.backward()
                optimizer.step()

                epoch_train_loss += loss.item()
                num_batches += 1

                # Print progress
                if batch_idx % print_interval == 0:
                    print(
                        f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_loader)}, "
                        f"Loss: {loss.item():.4f}"
                    )

            avg_train_loss = epoch_train_loss / num_batches
            train_losses.append(avg_train_loss)

            # Validation
            avg_val_loss = None

            if val_dataset is not None:
                self.criticality_model.eval()
                val_loss = 0.0
                val_batches = 0

                with torch.no_grad():
                    for features, labels in self.val_loader:
                        features, labels = features.to(self.device), labels.to(
                            self.device
                        )
                        predictions = self.criticality_model(features)
                        loss = criterion(predictions, labels)
                        val_loss += loss.item()
                        val_batches += 1

                avg_val_loss = val_loss / val_batches
                val_losses.append(avg_val_loss)

            # Print epoch summary
            if val_dataset is not None:
                print(
                    f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}, "
                    f"Val Loss: {avg_val_loss:.4f}"
                )
            else:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}")

        print("Criticality model training completed!")
        return {
            "train_losses": train_losses,
            "val_losses": val_losses if val_dataset is not None else None,
        }

    def train_timing_predictor(self, timing_dataset: List[Dict]):
        """
        Train the timing predictor.

        Args:
            timing_dataset: Timing dataset
        """
        print("Training timing predictor...")
        self.timing_predictor.train(timing_dataset)
        print("Timing predictor training completed!")

    def predict_criticality(self, features: torch.Tensor) -> torch.Tensor:
        """
        Predict criticality for given features.

        Args:
            features: Input features tensor

        Returns:
            Criticality predictions
        """
        self.criticality_model.eval()
        with torch.no_grad():
            features = features.to(self.device)
            predictions = self.criticality_model(features)
        return predictions

    def voting_mechanism(
        self, constraint_predictions: List[torch.Tensor], threshold: float = 0.5
    ) -> torch.Tensor:
        """
        Apply voting mechanism across multiple constraints.

        Args:
            constraint_predictions: List of prediction tensors for each constraint
            threshold: Probability threshold to count a prediction as a vote.

        Returns:
            Voting vector with vote counts for each terminal
        """
        # A prediction is a "vote" if its probability is over the threshold.
        # We convert the list of probability tensors to a list of binary vote tensors.
        votes = [(pred > threshold).int() for pred in constraint_predictions]

        # Stack votes and sum across constraints to get vote counts for each terminal.
        stacked_votes = torch.stack(votes, dim=0)
        voting_vector = torch.sum(stacked_votes, dim=0)
        return voting_vector
