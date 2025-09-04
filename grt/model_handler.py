# ==============================================================================
# 5. OUTPUT MODEL
# ==============================================================================

import json
import numpy as np
import os
import torch

from grt.model_creation import CriticalityPredictor, TimingPredictor
from typing import List, Tuple, Dict


class GRTModelHandler:
    """
    Utility class for saving and loading trained GRT models.
    """

    @staticmethod
    def save_models(
        criticality_model: CriticalityPredictor,
        timing_predictor: TimingPredictor,
        grammar_terminals: List[str],
        training_history: Dict,
        eval_results: Dict,
        save_dir: str = "grt_models",
    ):
        """
        Save trained GRT models and metadata.

        Args:
            criticality_model: Trained criticality prediction model
            timing_predictor: Trained timing predictor
            grammar_terminals: List of grammar terminal names
            training_history: Training history dictionary
            eval_results: Evaluation results dictionary
            save_dir: Directory to save models
        """
        os.makedirs(save_dir, exist_ok=True)

        # Save criticality model
        torch.save(
            {
                "model_state_dict": criticality_model.state_dict(),
                "model_config": {
                    "input_size": criticality_model.input_size,
                    "num_terminals": criticality_model.num_terminals,
                    "embedding_dim": criticality_model.embedding_dim,
                    "num_hidden_layers": criticality_model.num_hidden_layers,
                },
                "architecture_info": str(criticality_model),
            },
            os.path.join(save_dir, "criticality_model.pth"),
        )

        # Save timing predictor
        np.save(
            os.path.join(save_dir, "timing_predictor.npy"),
            timing_predictor.average_time_savings,
        )

        # Save metadata
        # Use .get() for safer dictionary access to prevent KeyErrors
        overall_eval = eval_results.get("overall", {})
        per_terminal_eval = eval_results.get("per_terminal", {})

        metadata = {
            "grammar_terminals": grammar_terminals,
            "num_terminals": len(grammar_terminals),
            "training_history": training_history,
            "evaluation_results": {
                "overall_accuracy": overall_eval.get("accuracy"),
                "overall_f1": overall_eval.get("f1"),
                "per_terminal_f1": {
                    name: metrics.get("f1")
                    for name, metrics in per_terminal_eval.items()
                },
            },
            # Fetch model parameters directly from the model object
            # to ensure metadata is always accurate and not hardcoded.
            "model_parameters": {
                "input_vector_size": criticality_model.input_size,
                "embedding_dim": criticality_model.embedding_dim,
                "hidden_layers": criticality_model.num_hidden_layers,
                "epochs_trained": len(training_history.get("train_losses", [])),
            },
        }

        with open(os.path.join(save_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"Models saved to directory: {save_dir}")
        print(f"  - criticality_model.pth: Neural network weights")
        print(f"  - timing_predictor.npy: Timing predictor data")
        print(f"  - metadata.json: Model configuration and results")

        return save_dir

    @staticmethod
    def load_models(
        save_dir: str,
    ) -> Tuple[CriticalityPredictor, TimingPredictor, Dict]:
        """
        Load trained GRT models.

        Args:
            save_dir: Directory containing saved models

        Returns:
            Tuple of (criticality_model, timing_predictor, metadata)
        """
        # Load metadata
        with open(os.path.join(save_dir, "metadata.json"), "r") as f:
            metadata = json.load(f)

        # Reconstruct criticality model
        model_checkpoint = torch.load(
            os.path.join(save_dir, "criticality_model.pth"), map_location="cpu"
        )
        config = model_checkpoint["model_config"]

        criticality_model = CriticalityPredictor(
            input_size=config["input_size"],
            num_terminals=config["num_terminals"],
            embedding_dim=config["embedding_dim"],
            num_hidden_layers=config["num_hidden_layers"],
        )
        criticality_model.load_state_dict(model_checkpoint["model_state_dict"])

        # Load timing predictor
        timing_predictor = TimingPredictor(num_terminals=metadata["num_terminals"])
        timing_predictor.average_time_savings = np.load(
            os.path.join(save_dir, "timing_predictor.npy")
        )
        timing_predictor.is_trained = True

        print(f"Models loaded from directory: {save_dir}")

        return criticality_model, timing_predictor, metadata
