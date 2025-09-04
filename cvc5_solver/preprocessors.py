from string import punctuation, whitespace


class Preprocessor:
    def string_preprocessor(self, examples):
        characters = set()
        symbols = set()

        for *inputs, output in examples:
            if isinstance(output, str):
                for output_char in output:
                    if output_char in punctuation + whitespace:
                        symbols.add(output_char)

                    for input_word in inputs:
                        if isinstance(input_word, str):
                            if output_char.isalnum() and output_char not in input_word:
                                characters.add(output_char)

                            for input_char in input_word:
                                if input_char in punctuation + whitespace:
                                    symbols.add(input_char)

        return list(characters), list(symbols)
