from typing import Callable, Optional
from math import log, exp


class Activation:
    def __init__(self, func: Optional[Callable[[float], float]]):
        self.func: Callable[[float], float] = func

    def call(self, x):
        if self.func:
            return self.func(x)
        return x

    def derivative(self, x):
        """
        Derivative of the Activation function
        """


class SoftPlus(Activation):

    def __func(self, x):
        return log(1 + exp(x))

    def __init__(self):
        super().__init__(func=self.__func)

    def derivative(self, x):
        return exp(x) / (1 + exp(x))


class ReLU(Activation):

    def __func(self, x):
        return max(0, x)

    def __init__(self):
        super().__init__(func=self.__func)

    def derivative(self, x):
        return 0 if x < 0 else 1


class Linear(Activation):

    def __init__(self):
        super().__init__(func=None)  # Default is f(x) = x

    def derivative(self, x):
        return 1
