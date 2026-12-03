"""Optimal experimental design with double-precision ROL models."""
from weakref import WeakKeyDictionary

from .getTypeName import trackedTypes, tracked_arguments, tracking_method, withTrackingConstructor
from .pyrol.ROL import OED


# Factory.get returns a native Problem. Keep its Python inputs alive for as
# long as the problem is in use, including when a Solver owns the last reference.
_problem_inputs = WeakKeyDictionary()


class Factory(withTrackingConstructor("Factory", OED.Factory_double_t)):
    """Build an optimal design problem from a model, sampler and moment operator."""

    setBudgetConstraint = tracking_method(OED.Factory_double_t.setBudgetConstraint)
    setProbabilityVector = tracking_method(OED.Factory_double_t.setProbabilityVector)

    def get(self, *args, **kwargs):
        problem = super().get(*args, **kwargs)
        _problem_inputs[problem] = (self, *tracked_arguments(*args, **kwargs))
        return problem


class StdMomentOperator(withTrackingConstructor("StdMomentOperator", OED.StdMomentOperator_double_t)):
    """Dense moment operator for parameters backed by ROL StdVector."""

    setPerturbation = tracking_method(OED.StdMomentOperator_double_t.setPerturbation)


trackedTypes.update((OED.Factory_double_t, OED.MomentOperator_double_t, OED.Noise_double_t))
