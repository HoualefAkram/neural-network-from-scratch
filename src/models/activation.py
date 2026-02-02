from typing import Callable, Optional
from math import log, exp


class Activation:

    def __init__(
        self,
        func: Callable[[float], float],
        derivative: Callable[[float], float],
    ):
        self.__func: Callable[[float], float] = func
        self.__derivative: Callable[[float], float] = derivative

    def call(self, x) -> float:
        if self.__func:
            return self.__func(x)
        return x

    def df(self, x) -> float:
        return self.__derivative(x)


class SoftPlus(Activation):

    def __func(self, x) -> float:
        return log(1 + exp(x))

    def __derivative(self, x) -> float:
        return exp(x) / (1 + exp(x))

    def __init__(self):
        super().__init__(func=self.__func, derivative=self.__derivative)


class ReLU(Activation):

    def __func(self, x) -> float:
        return max(0, x)

    def __derivative(self, x) -> float:
        return 0 if x < 0 else 1

    def __init__(self):
        super().__init__(func=self.__func, derivative=self.__derivative)


class Linear(Activation):

    def __func(self, x):
        return x

    def __derivative(self, x):
        return 1

    def __init__(self):
        super().__init__(func=self.__func, derivative=self.__derivative)
