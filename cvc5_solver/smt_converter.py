import re

from cvc5.cvc5_python_base import Solver, Kind, Term
from typing import Dict


class SMTConverter:
    def __init__(self, solver: Solver, var_map: Dict[str, Term]):
        self.solver = solver
        self.var_map = var_map

    def _tokenize(self, smt: str):
        token_pattern = r"\"[^\"]*\"|\(|\)|[^\s()]+"
        return re.findall(token_pattern, smt)

    def _parse(self, tokens):
        def helper(it):
            result = []

            for tok in it:
                if tok == "(":
                    result.append(helper(it))
                elif tok == ")":
                    return result
                else:
                    result.append(tok)

            return result

        return helper(iter(tokens))

    def _build_term(self, ast):
        if isinstance(ast, str):
            if ast.isdigit():
                return self.solver.mkInteger(int(ast))

            if ast.startswith('"') and ast.endswith('"'):
                return self.solver.mkString(ast.strip('"'))

            if ast in self.var_map:
                return self.var_map[ast]

            return ast

        op = ast[0]

        if op == "*":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.MULT, self._build_term(a), self._build_term(b)
            )
        elif op == "+":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.ADD, self._build_term(a), self._build_term(b)
            )
        elif op == "-":
            try:
                _, a, b = ast
                return self.solver.mkTerm(
                    Kind.SUB, self._build_term(a), self._build_term(b)
                )
            except:
                _, a = ast
                return self.solver.mkTerm(Kind.NEG, self._build_term(a))
        elif op == "<":
            _, a, b = ast
            return self.solver.mkTerm(Kind.LT, self._build_term(a), self._build_term(b))
        elif op == "<=":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.LEQ, self._build_term(a), self._build_term(b)
            )
        elif op == "=":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.EQUAL, self._build_term(a), self._build_term(b)
            )
        elif op == ">":
            _, a, b = ast
            return self.solver.mkTerm(Kind.GT, self._build_term(a), self._build_term(b))
        elif op == ">=":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.GEQ, self._build_term(a), self._build_term(b)
            )
        elif op == "^":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.POW, self._build_term(a), self._build_term(b)
            )
        elif op == "abs":
            _, a = ast
            return self.solver.mkTerm(Kind.ABS, self._build_term(a))
        elif op == "and":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.AND, self._build_term(a), self._build_term(b)
            )
        elif op == "div":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.DIV, self._build_term(a), self._build_term(b)
            )
        elif op == "ite":
            _, a, b, c = ast
            return self.solver.mkTerm(
                Kind.ITE, self._build_term(a), self._build_term(b), self._build_term(c)
            )
        elif op == "not":
            _, a = ast
            return self.solver.mkTerm(Kind.NOT, self._build_term(a))
        elif op == "or":
            _, a, b = ast
            return self.solver.mkTerm(Kind.OR, self._build_term(a), self._build_term(b))
        elif op == "re.++":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.REGEXP_CONCAT, self._build_term(a), self._build_term(b)
            )
        elif op == "sqrt":
            _, a = ast
            return self.solver.mkTerm(Kind.SQRT, self._build_term(a))
        elif op == "str.++":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.STRING_CONCAT, self._build_term(a), self._build_term(b)
            )
        elif op == "str.<":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.STRING_LT, self._build_term(a), self._build_term(b)
            )
        elif op == "str.<=":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.STRING_LEQ, self._build_term(a), self._build_term(b)
            )
        elif op == "str.at":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.STRING_CHARAT, self._build_term(a), self._build_term(b)
            )
        elif op == "str.contains":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.STRING_CONTAINS, self._build_term(a), self._build_term(b)
            )
        elif op == "str.from_int":
            _, a = ast
            return self.solver.mkTerm(Kind.STRING_FROM_INT, self._build_term(a))
        elif op == "str.indexof":
            _, a, b, c = ast
            return self.solver.mkTerm(
                Kind.STRING_INDEXOF,
                self._build_term(a),
                self._build_term(b),
                self._build_term(c),
            )
        elif op == "str.indexof_re":
            _, a, b, c = ast
            return self.solver.mkTerm(
                Kind.STRING_INDEXOF_RE,
                self._build_term(a),
                self._build_term(b),
                self._build_term(c),
            )
        elif op == "str.len":
            _, a = ast
            return self.solver.mkTerm(Kind.STRING_LENGTH, self._build_term(a))
        elif op == "str.prefixof":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.STRING_PREFIX, self._build_term(a), self._build_term(b)
            )
        elif op == "str.replace_all":
            _, a, b, c = ast
            return self.solver.mkTerm(
                Kind.STRING_REPLACE_ALL,
                self._build_term(a),
                self._build_term(b),
                self._build_term(c),
            )
        elif op == "str.rev":
            _, a = ast
            return self.solver.mkTerm(Kind.STRING_REV, self._build_term(a))
        elif op == "str.substr":
            _, a, b, c = ast
            return self.solver.mkTerm(
                Kind.STRING_SUBSTR,
                self._build_term(a),
                self._build_term(b),
                self._build_term(c),
            )
        elif op == "str.suffixof":
            _, a, b = ast
            return self.solver.mkTerm(
                Kind.STRING_SUFFIX, self._build_term(a), self._build_term(b)
            )
        elif op == "str.to_int":
            _, a = ast
            return self.solver.mkTerm(Kind.STRING_TO_INT, self._build_term(a))
        elif op == "str.to_lower":
            _, a = ast
            return self.solver.mkTerm(Kind.STRING_TO_LOWER, self._build_term(a))
        elif op == "str.to_re":
            _, a = ast
            return self.solver.mkTerm(Kind.STRING_TO_REGEXP, self._build_term(a))
        elif op == "str.to_upper":
            _, a = ast
            return self.solver.mkTerm(Kind.STRING_TO_UPPER, self._build_term(a))
        elif op == "xor":
            _, a = ast
            return self.solver.mkTerm(Kind.XOR, self._build_term(a))
        else:
            raise NotImplementedError(f"Operator {op} not supported")

    def convert(self, f: str):
        tokens = self._tokenize(f)
        ast = self._parse(tokens)[0]
        # Structure: ["define-fun", name, args, return_type, body]
        body = ast[4]
        return_type = ast[3]
        return self._build_term(body), return_type
