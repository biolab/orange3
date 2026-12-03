import sklearn.svm as skl_svm
import numpy as np

from Orange.regression import SklLearner, SklModel
from Orange.preprocess import Normalize

__all__ = ["SVRLearner", "LinearSVRLearner", "NuSVRLearner"]

svm_pps = SklLearner.preprocessors + [Normalize()]


class SVMModel(SklModel):
    # If the model does not provide support vectors, this will raise an
    # AttributeError, which is the expected behavior.
    @property
    def support_(self):
        if np.any(self.used_instances_ids == -1):
            raise AttributeError(
                "Some support vector indices are unknown "
                "because the model was trained on different data.")
        # If None, it is supposed to fail, pylint: disable=unsubscriptable-object
        return self.used_instances_ids[self.skl_model.support_]

    @property
    def support_vectors_(self):
        return self.original_data.X[self.support_]


class SVMLearnerBase(SklLearner):
    __returns__ = SVMModel
    preprocessors = svm_pps


class SVRLearner(SVMLearnerBase):
    __wraps__ = skl_svm.SVR

    def __init__(self, kernel='rbf', degree=3, gamma="auto", coef0=0.0,
                 tol=0.001, C=1.0, epsilon=0.1, shrinking=True,
                 cache_size=200, max_iter=-1, preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        self.params = vars()


class LinearSVRLearner(SVMLearnerBase):
    __wraps__ = skl_svm.LinearSVR

    def __init__(self, epsilon=0., tol=.0001, C=1., loss='epsilon_insensitive',
                 fit_intercept=True, intercept_scaling=1., dual=True,
                 random_state=None, max_iter=1000, preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        self.params = vars()


class NuSVRLearner(SVMLearnerBase):
    __wraps__ = skl_svm.NuSVR

    def __init__(self, nu=0.5, C=1.0, kernel='rbf', degree=3, gamma="auto",
                 coef0=0.0, shrinking=True, tol=0.001,
                 cache_size=200, max_iter=-1, preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        self.params = vars()


if __name__ == '__main__':
    import Orange

    data = Orange.data.Table('housing')
    learners = [SVRLearner(), LinearSVRLearner(), NuSVRLearner()]
    res = Orange.evaluation.CrossValidation(data, learners)
    for l, ca in zip(learners, Orange.evaluation.RMSE(res)):
        print("learner: {}\nRMSE: {}\n".format(l, ca))
