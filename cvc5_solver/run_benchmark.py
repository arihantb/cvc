import time

from preprocessors import Preprocessor
from solver import CVCSolver

# Run the following benchmark on the solver
benchmark = [
    ("this is long text", "long"),
    ("now comes another big sentence", "big"),
    ("testing another string", "another"),
    ("test example", "test"),
]

solver = CVCSolver()
solver.initialize()
preprocessor = Preprocessor()
solver.add_input_variables({"w": "this is long text"})
solver.init_grammar("text")
solver.add_constant_rules(preprocessor.string_preprocessor, benchmark)
solver.add_rules()
solver.init_function("text")
solver.add_examples(benchmark)

start = time.time()
solver.solve()
params, synthesized_function = solver.get_solution()
end = time.time()

print(f"Solution: {str(synthesized_function) if synthesized_function else None}")
print(f"Elapsed Time: {round(end - start, 2)}")
