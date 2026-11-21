import numpy as np
import sklearn.svm as skl_svm

from Orange.classification import SklLearner, SklModel
from Orange.preprocess import AdaptiveNormalize


__all__ = ["SVMLearner", "LinearSVMLearner", "NuSVMLearner"]

svm_pps = SklLearner.preprocessors + [AdaptiveNormalize()]


class SVMModel(SklModel):
    # If the model does not provide support vectors, this will raise an
    # AttributeError, which is the expected behavior.
    @property
    def support_(self):
        if np.any(self.used_instances_ids == -1):
            raise AttributeError(
                "Some support vector indices are unknown "
                "because the model was trained on different data.")
        return self.used_instances_ids[self.skl_model.support_]

    @property
    def support_vectors_(self):
        return self.original_data.X[self.support_]


class SVMLearnerBase(SklLearner):
    __returns__ = SVMModel
    preprocessors = svm_pps


class SVMLearner(SVMLearnerBase):
    __wraps__ = skl_svm.SVC

    def __init__(self, C=1.0, kernel='rbf', degree=3, gamma="auto",
                 coef0=0.0, shrinking=True, probability=False,
                 tol=0.001, cache_size=200, max_iter=-1,
                 preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        self.params = vars()

class LinearSVMLearner(SVMLearnerBase):
    __wraps__ = skl_svm.LinearSVC

    def __init__(self, penalty='l2', loss='squared_hinge', dual=True,
                 tol=0.0001, C=1.0, multi_class='ovr', fit_intercept=True,
                 intercept_scaling=True, random_state=None,
                 preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        self.params = vars()


class NuSVMLearner(SVMLearnerBase):
    __wraps__ = skl_svm.NuSVC

    def __init__(self, nu=0.5, kernel='rbf', degree=3, gamma="auto", coef0=0.0,
                 shrinking=True, probability=False, tol=0.001, cache_size=200,
                 max_iter=-1, preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        self.params = vars()


if __name__ == '__main__':
    from Orange.evaluation import CrossValidation, CA
    from Orange.data import Table

    data_ = Table('iris')
    learners = [SVMLearner(), NuSVMLearner(), LinearSVMLearner()]
    res = CrossValidation()(data_, learners)
    for l, ca in zip(learners, CA()(res)):
        print("learner: {}\nCA: {}\n".format(l, ca))
