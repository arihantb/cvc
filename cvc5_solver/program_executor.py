from cvc5.cvc5_python_base import Solver, Kind
from typing import List

from cvc5_solver.smt_converter import SMTConverter


def get_output(f: str, inputs: List[str]) -> str:
    solver = Solver()
    solver.setOption("produce-models", "true")
    solver.setLogic("ALL")

    # Assign the actual input values to the args
    substitutions = list(map(lambda x: solver.mkString(x), inputs))
    arguments = {
        var: solver.mkConst(solver.getStringSort(), var)
        for var in "wxyz"[: len(inputs)]
    }

    converter = SMTConverter(solver, arguments)
    f_term, return_type = converter.convert(f)

    # Map return type string to cvc5 sort
    if return_type == "String":
        out_sort = solver.getStringSort()
    elif return_type == "Int":
        out_sort = solver.getIntegerSort()
    elif return_type == "Bool":
        out_sort = solver.getBooleanSort()
    else:
        raise ValueError(f"Unsupported return type: {return_type}")

    # Now declare "result"
    result = solver.mkConst(out_sort, "result")
    solver.assertFormula(
        solver.mkTerm(
            Kind.EQUAL,
            result,
            f_term.substitute(list(arguments.values()), substitutions),
        )
    )

    def ff():
        if True:
            if True:
                if True:
                    if True:
                        if True:
                            return True

    sat = solver.checkSat()

    if sat.isSat():
        return str(solver.getValue(result))

    return ""
