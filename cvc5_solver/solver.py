from cvc5.cvc5_python_base import Solver, Kind
from typing import List, Tuple, Dict, Any


class CVCSolver(Solver):
    def initialize(self, sygus_stream: bool = False):
        self.setOption("sygus", "true")
        self.setOption("incremental", "false")
        self.setOption("rlimit-per", "3000000")
        self.setOption("rlimit", "3000000")

        if sygus_stream:
            self.setOption("sygus-stream", "true")

        # String and Linear Integer Arithmetic
        self.setLogic("SLIA")

        self.string_sort = self.getStringSort()
        self.integer_sort = self.getIntegerSort()
        self.real_sort = self.getRealSort()
        self.boolean_sort = self.getBooleanSort()

        self.solution = None

        self.nt_string = self.mkVar(self.string_sort, "nt_string")
        self.nt_integer = self.mkVar(self.integer_sort, "nt_int")
        self.nt_real = self.mkVar(self.real_sort, "nt_real")
        self.nt_boolean = self.mkVar(self.boolean_sort, "nt_boolean")

        self.string_rules = {
            "charat": [
                self.mkTerm(Kind.STRING_CHARAT, self.nt_string, self.nt_integer)
            ],
            "concat": [self.mkTerm(Kind.STRING_CONCAT, self.nt_string, self.nt_string)],
            "replaceall": [
                self.mkTerm(
                    Kind.STRING_REPLACE_ALL,
                    self.nt_string,
                    self.nt_string,
                    self.nt_string,
                )
            ],
            "reverse": [self.mkTerm(Kind.STRING_REV, self.nt_string)],
            "substr": [
                self.mkTerm(
                    Kind.STRING_SUBSTR, self.nt_string, self.nt_integer, self.nt_integer
                )
            ],
            "sfri": [self.mkTerm(Kind.STRING_FROM_INT, self.nt_integer)],
            "lower": [self.mkTerm(Kind.STRING_TO_LOWER, self.nt_string)],
            "upper": [self.mkTerm(Kind.STRING_TO_UPPER, self.nt_string)],
            "itestr": [
                self.mkTerm(Kind.ITE, self.nt_boolean, self.nt_string, self.nt_string)
            ],
        }

        self.integer_rules = {
            "nums": list(map(lambda x: self.mkInteger(x), range(10))),
            "abs": [self.mkTerm(Kind.ABS, self.nt_integer)],
            "neg": [self.mkTerm(Kind.NEG, self.nt_integer)],
            "add": [self.mkTerm(Kind.ADD, self.nt_integer, self.nt_integer)],
            "sub": [self.mkTerm(Kind.SUB, self.nt_integer, self.nt_integer)],
            "mult": [self.mkTerm(Kind.MULT, self.nt_integer, self.nt_integer)],
            "indexof": [
                self.mkTerm(
                    Kind.STRING_INDEXOF, self.nt_string, self.nt_string, self.nt_integer
                )
            ],
            "length": [self.mkTerm(Kind.STRING_LENGTH, self.nt_string)],
            "stoi": [self.mkTerm(Kind.STRING_TO_INT, self.nt_string)],
            "iteint": [
                self.mkTerm(Kind.ITE, self.nt_boolean, self.nt_integer, self.nt_integer)
            ],
        }

        self.real_rules = {
            "division": [self.mkTerm(Kind.DIVISION, self.nt_integer, self.nt_integer)],
            "pow": [self.mkTerm(Kind.POW, self.nt_real, self.nt_real)],
            "sqrt": [self.mkTerm(Kind.SQRT, self.nt_real)],
            "itereal": [
                self.mkTerm(Kind.ITE, self.nt_boolean, self.nt_real, self.nt_real)
            ],
        }

        self.boolean_rules = {
            "and": [self.mkTerm(Kind.AND, self.nt_boolean, self.nt_boolean)],
            "or": [self.mkTerm(Kind.OR, self.nt_boolean, self.nt_boolean)],
            "xor": [self.mkTerm(Kind.XOR, self.nt_boolean, self.nt_boolean)],
            "not": [self.mkTerm(Kind.NOT, self.nt_boolean)],
            "int_eq": [self.mkTerm(Kind.EQUAL, self.nt_integer, self.nt_integer)],
            "int_leq": [self.mkTerm(Kind.LEQ, self.nt_integer, self.nt_integer)],
            "int_leqs": list(
                map(
                    lambda x: self.mkTerm(Kind.LEQ, x, self.nt_integer),
                    self.integer_rules["nums"],
                )
            ),
            "int_lt": [self.mkTerm(Kind.LT, self.nt_integer, self.nt_integer)],
            "int_lts": list(
                map(
                    lambda x: self.mkTerm(Kind.LT, x, self.nt_integer),
                    self.integer_rules["nums"],
                )
            ),
            "int_geq": [self.mkTerm(Kind.GEQ, self.nt_integer, self.nt_integer)],
            "int_geqs": list(
                map(
                    lambda x: self.mkTerm(Kind.GEQ, x, self.nt_integer),
                    self.integer_rules["nums"],
                )
            ),
            "int_gt": [self.mkTerm(Kind.GT, self.nt_integer, self.nt_integer)],
            "int_gts": list(
                map(
                    lambda x: self.mkTerm(Kind.GT, x, self.nt_integer),
                    self.integer_rules["nums"],
                )
            ),
            "str_eq": [self.mkTerm(Kind.EQUAL, self.nt_string, self.nt_string)],
            "str_leq": [self.mkTerm(Kind.STRING_LEQ, self.nt_string, self.nt_string)],
            "str_lt": [self.mkTerm(Kind.STRING_LT, self.nt_string, self.nt_string)],
            "contains": [
                self.mkTerm(Kind.STRING_CONTAINS, self.nt_string, self.nt_string)
            ],
            "prefix": [self.mkTerm(Kind.STRING_PREFIX, self.nt_string, self.nt_string)],
            "suffix": [self.mkTerm(Kind.STRING_SUFFIX, self.nt_string, self.nt_string)],
        }

    def add_input_variables(self, input_variables: Dict[str, Any]) -> None:
        self.int_vars = []
        self.str_vars = []

        # Infer variable type from the type of the example value provided
        for name, example_value in input_variables.items():
            match example_value:
                case int():
                    self.int_vars.append(self.mkVar(self.integer_sort, name))
                case _:  # Default to string for any non-integer type
                    self.str_vars.append(self.mkVar(self.string_sort, name))

    def add_constant_rules(self, preprocessor, examples: List[Tuple[str, str]]) -> None:
        character_vars, symbol_vars = preprocessor(examples)

        self.constant_rules = {
            "characters": list(map(lambda x: self.mkString(x), character_vars)),
            "symbols": list(map(lambda x: self.mkString(x), symbol_vars)),
        }

    def init_grammar(self, output: str | int) -> None:
        match output:
            case int():
                nts = [
                    self.nt_integer,
                    self.nt_string,
                    self.nt_real,
                    self.nt_boolean,
                ]
            case _:
                nts = [
                    self.nt_string,
                    self.nt_integer,
                    self.nt_real,
                    self.nt_boolean,
                ]

        self.grammar = self.mkGrammar(self.int_vars + self.str_vars, nts)

    def init_function(self, output: str | int) -> None:
        match output:
            case int():
                output_sort = self.integer_sort
            case _:
                output_sort = self.string_sort

        self.f = self.synthFun(
            "f", self.int_vars + self.str_vars, output_sort, self.grammar
        )

    def add_rules(self) -> None:
        self.grammar.addRules(
            self.nt_string,
            self.str_vars
            + [y for x in self.constant_rules.values() for y in x]
            + [y for x in self.string_rules.values() for y in x],
        )
        self.grammar.addRules(
            self.nt_integer,
            self.int_vars + [y for x in self.integer_rules.values() for y in x],
        )
        self.grammar.addRules(
            self.nt_real, [y for x in self.real_rules.values() for y in x]
        )
        self.grammar.addRules(
            self.nt_boolean, [y for x in self.boolean_rules.values() for y in x]
        )

    def add_examples(self, examples: List[Tuple[str, str]]) -> None:
        def add_example(output: str, *inputs) -> None:
            int_inputs = []
            str_inputs = []

            for input in inputs:
                match input:
                    case int():
                        int_inputs.append(self.mkInteger(input))
                    case _:
                        str_inputs.append(self.mkString(input))

            match output:
                case int():
                    output_var = self.mkInteger(output)
                case _:
                    output_var = self.mkString(output)

            self.addSygusConstraint(
                self.mkTerm(
                    Kind.EQUAL,
                    self.mkTerm(Kind.APPLY_UF, self.f, *int_inputs, *str_inputs),
                    output_var,
                )
            )

        for example in examples:
            add_example(example[-1], *example[:-1])

    def solve(self) -> None:
        print("Trying to find the solution...")
        result = self.checkSynth()

        if result.hasSolution():
            self.solution = self.getSynthSolution(self.f)
            print("Solution found!")
        else:
            self.solution = None
            print("No solution found.")

    def get_solution(self) -> Tuple[List[str], str | None]:
        params = []
        body_str = None

        if self.solution and self.solution.getKind() == Kind.LAMBDA:
            # self.solution[0] is an iterable of the bound variables (Term objects)
            params = [str(p) for p in self.solution[0]]
            # self.solution[1] is the body of the lambda (a Term object)
            body_str = str(self.solution[1])

        return params, body_str
