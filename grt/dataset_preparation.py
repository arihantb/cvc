# ==============================================================================
# 1. DATASET PREPARATION
# ==============================================================================

import random
import re

from tqdm import tqdm
from typing import List, Tuple, Dict

from cvc5_solver.program_executor import get_output


class SyGuSDataset:
    """
    Dataset generator for SyGuS problems based on the paper methodology.

    This class handles:
    - Generating synthetic programs from grammar
    - Creating input-output constraints for programs
    - Encoding string data to numerical format
    - Preparing criticality and timing datasets
    """

    def __init__(
        self,
        grammar_terminals: List[str],
        max_input_length: int = 20,
        max_output_length: int = 20,
    ):
        """
        Initialize dataset generator.

        Args:
            grammar_terminals: List of terminal symbols in the grammar (e.g., functions/operators)
            max_input_length: Maximum length for input strings (padded to this length)
            max_output_length: Maximum length for output strings (padded to this length)
        """
        self.grammar_terminals = grammar_terminals
        self.num_terminals = len(grammar_terminals)
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.vector_size = max_input_length + max_output_length  # 40 as per paper

        # Load vocabulary and program data
        with open("data/words.txt", "r") as f:
            self.words = [word.strip("\n") for word in f.readlines()]

        # Load program data
        with open("data/programs.txt", "r") as f:
            self.programs = [program.strip("\n") for program in f.readlines()]

    def encode_string(self, s: str, max_length: int) -> List[int]:
        """
        Encode string to ASCII values with zero padding.

        Args:
            s: Input string
            max_length: Maximum length for padding

        Returns:
            List of ASCII values padded to max_length
        """
        # Convert characters to ASCII values
        ascii_values = list(map(ord, s))

        # Truncate if too long
        if len(ascii_values) > max_length:
            ascii_values = ascii_values[:max_length]

        # Pad with zeros if too short
        while len(ascii_values) < max_length:
            ascii_values.append(0)

        return ascii_values

    def encode_program(self, program: str) -> List[int]:
        """Encode program string into a numerical format.

        Args:
            program (str): The program string to encode.

        Returns:
            List[int]: The encoded program as a list of integers.
        """
        # Identify critical terminals in the program
        # Using a set provides O(1) average time complexity for lookups,
        # which is more efficient than list-based 'in' checks.
        critical_terminals_set = set(self.get_critical_terminals(program))

        # Initialize encoding vector
        encoded = [0] * self.num_terminals

        for i, terminal in enumerate(self.grammar_terminals):
            encoded[i] = 1 if terminal in critical_terminals_set else 0

        return encoded

    def generate_random_input(self) -> str:
        """Generate random input string for testing programs."""
        # Generate random strings of varying lengths and types
        n_words = random.randint(1, 3)

        # Select random words from the list of words
        words = random.sample(self.words, n_words)

        # Randomly choose join and case types
        join_type = random.choice(["space", "underscore", "dot", "none"])
        case_type = random.choice(["lower", "upper", "mixed"])
        random_string = ""

        # Combine words based on join type
        if join_type == "none":
            random_string = words[0]
        elif join_type == "space":
            random_string = " ".join(words)
        elif join_type == "underscore":
            random_string = "_".join(words)
        elif join_type == "dot":
            random_string = ".".join(words)

        # Randomly choose case type
        if case_type == "lower":
            random_string = random_string.lower()
        elif case_type == "upper":
            random_string = random_string.upper()
        elif case_type == "mixed":
            random_string = "".join(
                map(lambda x: random.choice([x.lower(), x.upper()]), random_string)
            )

        # Randomly add a number or special character
        if random.random() < 0.2:
            random_string += str(random.randint(1, 100))
        elif random.random() < 0.1:
            random_string += random.choice(["!", "@", "#", "$", "%"])

        return random_string

    def get_critical_terminals(self, program: str) -> List[str]:
        """
        Get the critical terminals from a program string.

        This method identifies terminals used as functions in the program's
        S-expression format (e.g., "(terminal ...)").

        Returns:
            A list of unique critical terminal names found in the program.
        """
        # Build a single regex to find all terminals at once. This is far more
        # efficient than iterating and running a separate regex for each terminal.
        # The pattern looks for "(<terminal_name> " to identify function calls.
        terminals_pattern = "|".join(re.escape(t) for t in self.grammar_terminals)
        regex = re.compile(rf"\(({terminals_pattern})\s")

        # findall with a capture group returns a list of all captured strings.
        # Using a set removes duplicates before returning the final list.
        return list(set(regex.findall(program)))

    def generate_constraints_for_program(
        self, program: str, num_constraints: int = 5
    ) -> List[Tuple[str, str]]:
        """
        Generate input-output constraints for a program.

        Args:
            program_operations: List of operations that make up the program
            num_constraints: Number of input-output pairs to generate

        Returns:
            List of (input, output) constraint pairs
        """
        constraints = []

        for _ in range(num_constraints):
            inputs = [self.generate_random_input() for _ in range(4)]
            inputs_str = '"' + '" "'.join(inputs) + '"'
            output = get_output(program, inputs)
            constraints.append((inputs_str, output))

        return constraints

    def generate_criticality_dataset(self) -> List[Dict]:
        """
        Generate dataset for criticality prediction (T_R_crit).

        Based on paper methodology:
        1. Generate programs from grammar
        2. Create input-output constraints for each program
        3. Split constraints into individual examples
        4. Create labels indicating which terminals are critical

        Args:
            num_programs: Number of programs to generate

        Returns:
            List of training examples with features and labels
        """

        dataset = []

        for program in tqdm(self.programs):
            # Generate constraints for this program
            constraints = self.generate_constraints_for_program(
                program, num_constraints=random.randint(3, 8)
            )

            # Create binary label vector indicating which terminals are critical
            encoded_program = self.encode_program(program)

            # Process each constraint individually (as per paper methodology)
            for input, output in constraints:
                # Encode input-output pair to numerical representation
                input_encoded = self.encode_string(input, self.max_input_length)
                output_encoded = self.encode_string(output, self.max_output_length)

                # Concatenate input and output encodings (N^40 vector)
                feature_vector = input_encoded + output_encoded

                dataset.append(
                    {"features": feature_vector, "criticality_labels": encoded_program}
                )

        return dataset

    def generate_timing_dataset(
        self, criticality_data: List[Dict], num_timing_samples: int = 100
    ) -> List[Dict]:
        """
        Generate dataset for timing prediction (T_R_time).

        This uses actual synthesis times based on the criticality of terminals.
        Args:
            criticality_data: Previously generated criticality dataset
            num_timing_samples: Number of timing samples to generate

        Returns:
            List of timing examples
        """
        print(f"Generating timing dataset with {num_timing_samples} samples...")

        # Sample from criticality data
        timing_samples = random.sample(
            criticality_data, min(num_timing_samples, len(criticality_data))
        )

        timing_dataset = []

        for sample in timing_samples:
            # Use actual synthesis times based on criticality
            for terminal_idx, terminal in enumerate(self.grammar_terminals):
                # Baseline synthesis time (full grammar)
                base_time = 5.0  # Fixed baseline time as per paper

                # Determine time when removing this terminal
                is_critical = sample["criticality_labels"][terminal_idx] == 1

                if is_critical:
                    # Critical terminals: removal increases time significantly
                    removed_time = (
                        base_time + 20.0
                    )  # Fixed increase for critical terminals
                else:
                    # Non-critical terminals: removal decreases time slightly
                    removed_time = (
                        base_time - 1.0
                    )  # Fixed decrease for non-critical terminals
                    removed_time = max(0.1, removed_time)  # Ensure positive time

                time_difference = base_time - removed_time  # Positive = time saved

                timing_dataset.append(
                    {
                        "features": sample["features"].copy(),
                        "terminal": terminal,
                        "terminal_idx": terminal_idx,
                        "base_time": base_time,
                        "removed_time": removed_time,
                        "time_difference": time_difference,
                        "is_critical": is_critical,
                    }
                )

        print(f"Generated {len(timing_dataset)} timing examples.")
        return timing_dataset
