import subprocess

from tqdm import tqdm


def generate_programs(n=10, out_file="captured.txt"):
    wrapper_code = """
from cvc5_solver.solver import CVCSolver

solver = CVCSolver()
solver.initialize(sygus_stream=True)
input_variables = {var: '' for var in 'wxyz'}
solver.add_input_variables(input_variables)
solver.init_grammar('')
solver.constant_rules = {'constants': []}
solver.add_rules()
solver.init_function('')
solver.solve()
"""

    proc = subprocess.Popen(
        ["python", "-u", "-c", wrapper_code],
        stdout=subprocess.PIPE,
        bufsize=8192,
        text=True,
    )

    line_count = 0
    buffer = []

    with open(out_file, "w") as fout:
        for line in tqdm(proc.stdout, total=n, unit_scale=True, ncols=100):
            buffer.append(line)
            line_count += 1

            if line_count % 100 == 0:
                fout.writelines(buffer)
                buffer.clear()

            if line_count >= n:
                break

        if buffer:
            fout.writelines(buffer)

    proc.terminate()
    proc.wait(timeout=1)
