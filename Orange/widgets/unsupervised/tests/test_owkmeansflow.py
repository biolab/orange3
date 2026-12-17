# pylint: disable=missing-docstring, protected-access
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from AnyQt.QtCore import QRectF, Qt
from AnyQt.QtGui import QColor

from Orange.clustering import kmeansflow as kmf
from Orange.data import (
    ContinuousVariable, DiscreteVariable, Domain, Table, Variable
)
from Orange.widgets.settings import ContextSetting
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.unsupervised.owkmeansflow import (
    ClusterBoxItem, DEFAULT_COLOR_MAP, FlowPathItem, NO_COLOR, OWKMeansFlow,
    PALETTE_FROM_DATA, PALETTES, SILHOUETTE, features_checksum,
)


def clusterings(name, k_min, k_max):
    data = Table(name)
    return data, kmf.cluster(kmf.preprocess(data), range(k_min, k_max + 1))


class TestClustering(unittest.TestCase):
    def test_preprocess_errors(self):
        self.assertRaises(ValueError, kmf.preprocess, None)
        domain = Domain([], DiscreteVariable("y", values=("a", "b")))
        data = Table(domain, np.empty((10, 0)), np.zeros(10))
        with self.assertRaisesRegex(ValueError, "missing features"):
            kmf.preprocess(data)

    def test_cluster(self):
        for name in ("iris", "heart_disease"):  # heart_disease has missing values
            data, labels = clusterings(name, 2, 5)
            self.assertEqual(sorted(labels), [2, 3, 4, 5])
            for k, lab in labels.items():
                self.assertEqual(len(lab), len(data))
                self.assertEqual(set(lab), set(range(k)))

    def test_cluster_reuses_known(self):
        data = kmf.preprocess(Table("iris"))
        known = {3: np.zeros(len(data), dtype=int)}
        labels = kmf.cluster(data, [2, 3], known)
        self.assertIs(labels[3], known[3])
        self.assertEqual(sorted(labels), [2, 3])

    def test_cluster_too_small(self):
        data = kmf.preprocess(Table("iris")[:5])
        self.assertRaises(ValueError, kmf.cluster, data, [2, 6])

    def test_transitions(self):
        data, labels = clusterings("iris", 2, 4)
        trans = kmf.transitions(labels)
        self.assertEqual(set(trans), {(2, 3), (3, 4)})
        for (k, k1), t in trans.items():
            self.assertEqual(t.shape, (k, k1))
            self.assertEqual(t.sum(), len(data))
            self.assertEqual(t[1, 2], np.sum((labels[k] == 1) & (labels[k1] == 2)))
            self.assertTrue(np.all(t.sum(axis=0) > 0))  # every cluster has inflow

    def test_silhouettes(self):
        from sklearn.metrics import silhouette_samples, silhouette_score
        data = kmf.preprocess(Table("iris"))
        labels = kmf.cluster(data, [2, 3])
        scores, cluster_scores = kmf.silhouettes(data, labels)
        self.assertEqual(sorted(scores), [2, 3])
        self.assertGreater(scores[2], 0.5)  # setosa is well separated
        for k, lab in labels.items():
            self.assertAlmostEqual(scores[k], silhouette_score(data.X, lab))
            sil = silhouette_samples(data.X, lab)
            np.testing.assert_almost_equal(
                cluster_scores[k], [sil[lab == c].mean() for c in range(k)])
        # undefined for a single cluster; NaN for empty clusters
        scores, cluster_scores = kmf.silhouettes(
            data, {2: np.zeros(len(data), dtype=int),
                   3: np.arange(len(data)) % 2})
        self.assertTrue(np.isnan(scores[2]))
        self.assertTrue(np.all(np.isnan(cluster_scores[2])))
        self.assertTrue(np.isfinite(scores[3]))
        self.assertTrue(np.isnan(cluster_scores[3][2]))

    def test_silhouettes_large_data(self):
        data = kmf.preprocess(Table("iris"))
        labels = kmf.cluster(data, [3])
        with patch.object(kmf, "SILHOUETTE_MAX_SAMPLES", 100):
            scores, cluster_scores = kmf.silhouettes(data, labels)
        np.testing.assert_almost_equal(
            cluster_scores[3],
            [kmf.simplified_silhouette(data.X, labels[3], 3)[labels[3] == c].mean()
             for c in range(3)])
        self.assertAlmostEqual(
            scores[3], kmf.simplified_silhouette(data.X, labels[3], 3).mean())

    def test_simplified_silhouette(self):
        import scipy.sparse as sp
        x = np.array([[0, 0], [0, 1], [10, 0], [10, 1], [5, 20.]])
        lab = np.array([0, 0, 1, 1, 2])
        sil = kmf.simplified_silhouette(x, lab, 4)  # cluster 3 is empty
        # a = 0.5 (distance to own centroid), b = 10.0125 (to the other)
        b = np.hypot(10, 0.5)
        np.testing.assert_almost_equal(sil[:4], (b - 0.5) / b)
        self.assertEqual(sil[4], 0)  # singleton
        np.testing.assert_almost_equal(
            kmf.simplified_silhouette(sp.csr_matrix(x), lab, 4), sil)
        # well separated data: close to the standard silhouette
        data = kmf.preprocess(Table("iris"))
        lab = kmf.cluster(data, [2])[2]
        from sklearn.metrics import silhouette_score
        self.assertAlmostEqual(
            kmf.simplified_silhouette(data.X, lab, 2).mean(),
            silhouette_score(data.X, lab), delta=0.15)


class TestStatistics(unittest.TestCase):
    def test_cluster_means(self):
        column = np.array([1, 2, 3, np.nan, 5, np.nan])
        labels = {2: np.array([0, 0, 1, 1, 1, 1]), 3: np.array([0, 1, 2, 2, 1, 2])}
        means = kmf.cluster_means(column, labels)
        np.testing.assert_equal(means[2], [1.5, 4])
        np.testing.assert_equal(means[3], [1, 3.5, 3])
        means = kmf.cluster_means(np.array([1, np.nan]), {2: np.array([0, 1])})
        np.testing.assert_equal(means[2], [1, np.nan])

    def test_cluster_distributions(self):
        column = np.array([0, 1, 1, np.nan, 2, 0])
        labels = {2: np.array([0, 0, 0, 1, 1, 1])}
        dist = kmf.cluster_distributions(column, 3, labels)[2]
        np.testing.assert_almost_equal(
            dist, [[1 / 3, 2 / 3, 0, 0], [1 / 3, 0, 1 / 3, 1 / 3]])

        heart, labels = clusterings("heart_disease", 2, 4)
        attr = next(a for a in heart.domain.attributes if a.is_discrete)
        dists = kmf.cluster_distributions(
            heart.get_column(attr), len(attr.values), labels)
        for k, dist in dists.items():
            self.assertEqual(dist.shape, (k, len(attr.values) + 1))
            np.testing.assert_almost_equal(dist.sum(axis=1), 1)

    def test_normalize_means(self):
        means = {2: np.array([1.0, 5.0]), 3: np.array([2.0, np.nan, 6.0])}
        norm, vmin, vmax = kmf.normalize_means(means)
        self.assertEqual((vmin, vmax), (1, 6))
        np.testing.assert_almost_equal(norm[2], [0, 0.8])
        np.testing.assert_almost_equal(norm[3], [0.2, 0.5, 1])
        norm, *_ = kmf.normalize_means({2: np.array([np.nan, np.nan])})
        np.testing.assert_equal(norm[2], [0.5, 0.5])

    def test_feature_relevance(self):
        heart, labels = clusterings("heart_disease", 2, 4)
        attrs = heart.domain.attributes  # mixed, with missing values
        scores = kmf.feature_relevance(heart, attrs, labels[4])
        self.assertEqual(len(scores), len(attrs))
        self.assertTrue(np.all(scores >= 0))

    def test_column_box_heights(self):
        h = kmf.column_box_heights([100, 1, 1], 200, 2, 10)
        self.assertAlmostEqual(h.sum() + 2 * 2, 200)
        self.assertGreaterEqual(h.min(), 10 - 1e-9)
        self.assertGreater(h[0], h[1])
        # min height cannot be satisfied: boxes shrink to fit
        h = kmf.column_box_heights([1] * 30, 100, 2, 6)
        self.assertAlmostEqual(h.sum() + 29 * 2, 100)
        # empty clusters
        h = kmf.column_box_heights([0, 0], 100, 2, 6)
        self.assertAlmostEqual(h.sum() + 2, 100)


class TestOrdering(unittest.TestCase):
    def test_crossings(self):
        w = np.array([[0, 1], [1, 0]])
        self.assertEqual(kmf.crossings([0, 1], [0, 1], w), 1)
        self.assertEqual(kmf.crossings([0, 1], [1, 0], w), 0)

    def test_crossings_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            na, nb = rng.integers(1, 8, size=2)
            w = rng.integers(0, 5, size=(na, nb)).astype(float)
            order_a, order_b = list(rng.permutation(na)), list(rng.permutation(nb))
            pa, pb = np.argsort(order_a), np.argsort(order_b)
            expected = sum(
                w[a1, b1] * w[a2, b2]
                for a1 in range(na) for b1 in range(nb)
                for a2 in range(na) for b2 in range(nb)
                if pa[a1] < pa[a2] and pb[b1] > pb[b2])
            self.assertEqual(kmf.crossings(order_a, order_b, w), expected)

    def total_crossings(self, orders, trans):
        return sum(kmf.crossings(orders[k], orders[k1], t)
                   for (k, k1), t in trans.items())

    def test_order_clusters(self):
        for k_max in (3, 5, 11):  # 3 uses hierarchy-preserving ordering
            _, labels = clusterings("iris", 2, k_max)
            trans = kmf.transitions(labels)
            orders = kmf.order_clusters(sorted(labels), trans)
            self.assertEqual(sorted(orders), sorted(labels))
            for k, order in orders.items():
                self.assertEqual(sorted(order), list(range(k)))
            identity = {k: list(range(k)) for k in labels}
            self.assertLessEqual(self.total_crossings(orders, trans),
                                 self.total_crossings(identity, trans))

    def test_siblings_stay_together(self):
        trans = {
            (2, 3): np.array([[40, 60, 0], [0, 30, 70]]),
            (3, 4): np.array([[20, 50, 0, 0], [0, 0, 40, 0], [0, 0, 0, 25]]),
        }
        orders = kmf.order_clusters([2, 3, 4], trans)
        pos = orders[3].index
        self.assertEqual(abs(pos(0) - pos(1)), 1)  # children of cluster 0

    def test_small_clusters_stay_with_parents(self):
        # cluster 2 at k=3 gets 2 instances from the lower cluster at k=2;
        # its flow is below min_flow, but it is drawn and must be ordered
        trans = {(2, 3): np.array([[50, 0, 0], [0, 48, 2]]),
                 (3, 4): np.array([[30, 20, 0, 0], [0, 0, 48, 0], [0, 0, 0, 2]])}
        orders = kmf.order_clusters([2, 3, 4], trans, min_flow=10)
        self.assertEqual(orders[3][0], 0)
        self.assertEqual(orders[4][-1], 3)

    def test_visible_flows(self):
        t = np.array([[50, 5, 0], [3, 40, 2]])
        np.testing.assert_equal(kmf.visible_flows(t, 10),
                                [[50, 0, 0], [0, 40, 2]])

    def test_best_orders_not_worse_than_sweep(self):
        _, labels = clusterings("housing", 2, 10)
        trans = kmf.transitions(labels)
        ks = sorted(labels)
        for min_flow in (1, 10):
            weights = [kmf.visible_flows(trans[(k, k1)], min_flow).astype(float)
                       for k, k1 in zip(ks, ks[1:])]
            sweep = dict(zip(ks, kmf._sweep_orders(ks, weights)))
            best = kmf.order_clusters(ks, trans, min_flow)
            visible = {key: kmf.visible_flows(t, min_flow)
                       for key, t in trans.items()}
            self.assertLessEqual(self.total_crossings(best, visible),
                                 self.total_crossings(sweep, visible))

    def test_incremental_ordering_keeps_previous_layers(self):
        _, labels = clusterings("housing", 2, 7)
        ks = sorted(labels)
        trans = kmf.transitions(labels)
        order1 = kmf.order_clusters(ks[:-1], trans)
        order2 = kmf.order_clusters(ks, trans, previous=order1)
        for k in ks[:-1]:
            self.assertEqual(order1[k], order2[k])
        self.assertEqual(sorted(order2[7]), list(range(7)))


class TestOWKMeansFlow(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWKMeansFlow)
        self.iris = Table("iris")

    def tearDown(self):
        self.widget.onDeleteWidget()
        super().tearDown()

    def send_and_wait(self, data):
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()

    def set_k(self, k_min=None, k_max=None):
        w = self.widget
        if k_min is not None:
            w.controls.k_min.setValue(k_min)
        if k_max is not None:
            w.controls.k_max.setValue(k_max)
        self.wait_until_finished()

    def select_color_var(self, var):
        w = self.widget
        row = w.color_vars.indexOf(var)
        w.color_list.setCurrentIndex(
            w.color_list.model().mapFromSource(w.color_vars.index(row)))

    @staticmethod
    def saved_value(settings, name):
        """Value of context setting for the last data"""
        value = settings["context_settings"][0]["values"][name]
        return value[0] if isinstance(value, tuple) else value

    def color_var_names(self):
        return [v.name for v in self.widget.color_vars
                if isinstance(v, Variable) and v is not SILHOUETTE]

    def test_clustering(self):
        w = self.widget
        self.send_and_wait(self.iris)
        self.assertFalse(w.Error.clustering_failed.is_shown())
        self.assertEqual(sorted(w.labels), list(range(2, 9)))
        self.assertEqual(len(w.scene.boxes), sum(range(2, 9)))

        self.send_and_wait(None)
        self.assertEqual(w.labels, {})
        self.assertEqual(len(w.scene.items()), 0)

        self.send_and_wait(Table("heart_disease"))  # has missing values
        self.assertFalse(w.Error.clustering_failed.is_shown())
        self.assertEqual(sorted(w.labels), list(range(2, 9)))

    def test_no_features(self):
        domain = Domain([], DiscreteVariable("y", values=("a", "b")))
        data = Table(domain, np.empty((20, 0)), np.zeros(20))
        self.send_and_wait(data)
        self.assertTrue(self.widget.Error.no_attributes.is_shown())
        self.send_and_wait(None)
        self.assertFalse(self.widget.Error.no_attributes.is_shown())

    def test_categorical_features(self):
        # zoo has only categorical features: they are one-hot encoded
        w = self.widget
        zoo = Table("zoo")
        self.send_and_wait(zoo)
        self.assertFalse(w.Error.no_attributes.is_shown())
        self.assertFalse(w.Error.clustering_failed.is_shown())
        self.assertEqual(sorted(w.labels), list(range(2, 9)))
        self.assertIn(SILHOUETTE, w.color_vars)
        self.assertGreater(len(w.preprocessed.domain.attributes),
                           len(zoo.domain.attributes))

    def test_preprocess_as_kmeans_widget(self):
        from Orange.preprocess import Normalize
        from Orange.clustering import KMeans
        for name in ("heart_disease", "zoo"):  # mixed, categorical
            data = Table(name)
            expected = Normalize()(data)
            for pp in KMeans.preprocessors:
                expected = pp(expected)
            np.testing.assert_almost_equal(kmf.preprocess(data).X, expected.X)

    def test_sparse_data(self):
        import scipy.sparse as sp
        w = self.widget
        data = self.iris.copy()
        with data.unlocked():
            data.X = sp.csr_matrix(data.X)
        self.send_and_wait(data)
        self.assertTrue(w.Warning.no_sparse_normalization.is_shown())
        self.assertFalse(w.Error.clustering_failed.is_shown())
        self.assertEqual(sorted(w.labels), list(range(2, 9)))
        self.send_and_wait(self.iris)
        self.assertFalse(w.Warning.no_sparse_normalization.is_shown())

    def test_too_small_data(self):
        self.send_and_wait(self.iris[:5])
        self.assertTrue(self.widget.Error.clustering_failed.is_shown())
        self.send_and_wait(self.iris)
        self.assertFalse(self.widget.Error.clustering_failed.is_shown())

    def test_invalid_k_range(self):
        w = self.widget
        self.send_and_wait(self.iris)
        w.k_min, w.k_max = 5, 3
        w._start_clustering()
        self.assertTrue(w.Error.invalid_k_range.is_shown())
        self.set_k(k_max=6)
        self.assertFalse(w.Error.invalid_k_range.is_shown())
        self.assertEqual(sorted(w.labels), [5, 6])

    def test_k_spins_keep_valid_range(self):
        w = self.widget
        self.send_and_wait(self.iris)
        self.set_k(k_min=10)
        self.assertEqual((w.k_min, w.k_max), (10, 11))
        self.set_k(k_max=4)
        self.assertEqual((w.k_min, w.k_max), (3, 4))

    def test_clusterings_are_cached(self):
        w = self.widget
        self.send_and_wait(self.iris)
        labels = dict(w.labels)
        with patch.object(w, "start") as start:
            self.set_k(k_max=6)
            start.assert_not_called()
        self.assertEqual(sorted(w.labels), list(range(2, 7)))
        self.set_k(k_max=9)
        for k in range(2, 9):
            self.assertIs(w.labels[k], labels[k])
        self.assertIn(9, w.labels)

    def test_new_data_resets_orders(self):
        w = self.widget
        self.send_and_wait(Table("housing"))
        self.set_k(k_max=7)
        self.send_and_wait(self.iris)
        self.set_k(k_max=9)
        ks = sorted(w.labels)
        self.assertEqual(ks, list(range(2, 10)))
        expected = kmf.order_clusters(
            ks, kmf.transitions(w.labels), w.min_flow_size,
            kmf.order_clusters(ks[:-1], kmf.transitions(w.labels), w.min_flow_size))
        self.assertEqual(w.scene.orders, expected)

    def test_columns_have_equal_height(self):
        w = self.widget
        self.send_and_wait(Table("housing"))
        self.set_k(k_max=12)
        extents = {}
        for (k, _), box in w.scene.boxes.items():
            r = box.rect()
            top, bottom = extents.get(k, (np.inf, -np.inf))
            extents[k] = (min(top, r.top()), max(bottom, r.bottom()))
        spans = [bottom - top for top, bottom in extents.values()]
        np.testing.assert_allclose(spans, spans[0])
        heights = {key: box.rect().height() for key, box in w.scene.boxes.items()}
        counts = np.bincount(w.labels[2])
        self.assertEqual(heights[(2, 0)] > heights[(2, 1)], counts[0] > counts[1])

    def test_flows(self):
        w = self.widget
        self.send_and_wait(self.iris)
        n_flows = len(w.scene.flows)
        for k1 in range(3, 9):
            for j in range(k1):  # every cluster has an incoming flow
                self.assertTrue(any(
                    flow.toolTip().startswith(f"K={k1 - 1} ")
                    and f"→ K={k1} Cluster {j} |" in flow.toolTip()
                    for flow in w.scene.flows.values()))
        w.controls.min_flow_size.setValue(40)
        self.assertLess(len(w.scene.flows), n_flows)

    def test_selection_output(self):
        w = self.widget
        self.assertIsNone(self.get_output(w.Outputs.selected_data))
        self.assertIsNone(self.get_output(w.Outputs.annotated_data))

        self.send_and_wait(self.iris)
        self.assertIsNone(self.get_output(w.Outputs.selected_data))
        annotated = self.get_output(w.Outputs.annotated_data)
        self.assertEqual(len(annotated), len(self.iris))
        self.assertEqual(np.sum(annotated.get_column("Selected")), 0)

        w.scene.item_clicked.emit((3, 1), Qt.NoModifier)
        selected = self.get_output(w.Outputs.selected_data)
        self.assertEqual(len(selected), np.sum(w.labels[3] == 1))
        annotated = self.get_output(w.Outputs.annotated_data)
        self.assertEqual(np.sum(annotated.get_column("Selected")), len(selected))
        self.assertGreaterEqual(w.scene.boxes[(3, 1)].pen().widthF(), 3)

        w.scene.item_clicked.emit(None, Qt.NoModifier)
        self.assertIsNone(self.get_output(w.Outputs.selected_data))

        w.scene.item_clicked.emit((8, 0), Qt.NoModifier)
        self.assertIsNotNone(self.get_output(w.Outputs.selected_data))
        self.set_k(k_max=6)  # selected k no longer shown
        self.assertIsNone(self.get_output(w.Outputs.selected_data))

    def test_multiple_selection(self):
        w = self.widget
        self.send_and_wait(self.iris)

        def selected():
            out = self.get_output(w.Outputs.selected_data)
            return set() if out is None else set(out.ids)

        def cluster(k, c):
            return set(self.iris.ids[w.labels[k] == c])

        w.scene.item_clicked.emit((3, 0), Qt.NoModifier)
        w.scene.item_clicked.emit((5, 1), Qt.ShiftModifier)
        w.scene.item_clicked.emit((8, 2), Qt.ControlModifier)
        self.assertEqual(w.selected, {(3, 0), (5, 1), (8, 2)})
        self.assertEqual(selected(), cluster(3, 0) | cluster(5, 1) | cluster(8, 2))
        for key in w.selected:
            self.assertGreaterEqual(w.scene.boxes[key].pen().widthF(), 3)
        annotated = self.get_output(w.Outputs.annotated_data)
        self.assertEqual(np.sum(annotated.get_column("Selected")), len(selected()))

        w.scene.item_clicked.emit((5, 1), Qt.ControlModifier)  # toggle off
        self.assertEqual(w.selected, {(3, 0), (8, 2)})
        self.assertLess(w.scene.boxes[(5, 1)].pen().widthF(), 3)
        w.scene.item_clicked.emit((3, 0), Qt.ShiftModifier)  # already selected
        self.assertEqual(w.selected, {(3, 0), (8, 2)})
        w.scene.item_clicked.emit(None, Qt.ShiftModifier)  # empty space: keep
        self.assertEqual(w.selected, {(3, 0), (8, 2)})

        self.set_k(k_max=6)  # k=8 no longer shown
        self.assertEqual(w.selected, {(3, 0)})
        self.assertEqual(selected(), cluster(3, 0))

        w.scene.item_clicked.emit((4, 1), Qt.NoModifier)  # plain click replaces
        self.assertEqual(w.selected, {(4, 1)})
        w.scene.item_clicked.emit(None, Qt.NoModifier)
        self.assertEqual(w.selected, set())
        self.assertIsNone(self.get_output(w.Outputs.selected_data))

    def test_flow_selection(self):
        w = self.widget
        self.send_and_wait(self.iris)
        labels = w.labels

        def selected():
            out = self.get_output(w.Outputs.selected_data)
            return set() if out is None else set(out.ids)

        flows = w.scene.flows
        flow = max(flows, key=lambda key: np.sum(
            (labels[key[0]] == key[1]) & (labels[key[2]] == key[3])))
        k, i, k1, j = flow
        in_flow = set(self.iris.ids[(labels[k] == i) & (labels[k1] == j)])

        w.scene.item_clicked.emit(flow, Qt.NoModifier)
        self.assertEqual(w.selected, {flow})
        self.assertEqual(selected(), in_flow)
        self.assertEqual(flows[flow].pen().color().rgb(),
                         QColor(255, 165, 0).rgb())

        # union with a box from another column
        w.scene.item_clicked.emit((8, 0), Qt.ShiftModifier)
        self.assertEqual(selected(), in_flow | set(self.iris.ids[labels[8] == 0]))
        annotated = self.get_output(w.Outputs.annotated_data)
        self.assertEqual(np.sum(annotated.get_column("Selected")), len(selected()))

        # selection is saved as literals
        settings = w.settingsHandler.pack_data(w)
        self.assertIn(flow, self.saved_value(settings, "selection"))

        # flows that are no longer shown are deselected
        w.controls.min_flow_size.setValue(1)
        trans = kmf.transitions(labels)
        k, i, k1, j = small = next(
            key for key in w.scene.flows
            if trans[key[0], key[2]][:, key[3]].argmax() != key[1])
        w.scene.item_clicked.emit(small, Qt.NoModifier)
        w.scene.item_clicked.emit((2, 0), Qt.ShiftModifier)
        w.controls.min_flow_size.setValue(trans[k, k1][i, j] + 1)
        self.assertNotIn(small, w.scene.flows)
        self.assertEqual(w.selected, {(2, 0)})
        self.assertEqual(selected(), set(self.iris.ids[labels[2] == 0]))

    def selected_ids(self):
        out = self.get_output(self.widget.Outputs.selected_data)
        return set() if out is None else set(out.ids)

    def test_flows_into_or_out_of_box_equal_box(self):
        w = self.widget
        self.send_and_wait(Table("housing"))
        for min_flow in (1, 10):
            w.controls.min_flow_size.setValue(min_flow)
            for (k, c) in w.scene.boxes:
                w.scene.item_clicked.emit((k, c), Qt.NoModifier)
                box = self.selected_ids()
                for end in ((2, 3), (0, 1)):  # incoming, outgoing
                    flows = [f for f in w.scene.flows
                             if (f[end[0]], f[end[1]]) == (k, c)]
                    if not flows:
                        continue
                    w.scene.item_clicked.emit(None, Qt.NoModifier)
                    for flow in flows:
                        w.scene.item_clicked.emit(flow, Qt.ControlModifier)
                    if min_flow == 1:  # all flows are shown
                        self.assertEqual(self.selected_ids(), box)
                    else:  # flows below min flow size are hidden
                        self.assertLessEqual(self.selected_ids(), box)

    def test_flows_attach_at_distinct_points(self):
        w = self.widget
        self.send_and_wait(Table("housing"))
        w.controls.min_flow_size.setValue(1)
        for (k, c), box in w.scene.boxes.items():
            rect = box.rect()
            for ends, x in (((0, 1), rect.right()), ((2, 3), rect.left())):
                ys = [flow.path().pointAtPercent(0 if ends == (0, 1) else 1)
                      for key, flow in w.scene.flows.items()
                      if (key[ends[0]], key[ends[1]]) == (k, c)]
                for point in ys:
                    self.assertAlmostEqual(point.x(), x)
                    self.assertTrue(rect.top() <= point.y() <= rect.bottom())
                self.assertEqual(len({round(p.y(), 6) for p in ys}), len(ys))

    def test_mouse_selects_clicked_flow(self):
        from AnyQt.QtTest import QTest
        w = self.widget
        self.send_and_wait(Table("housing"))
        w.show()
        for min_flow in (1, 10):
            w.controls.min_flow_size.setValue(min_flow)
            for key, flow in w.scene.flows.items():
                for t in (0.15, 0.85):  # near boxes, where flows used to overlap
                    point = w.view.mapFromScene(flow.path().pointAtPercent(t))
                    QTest.mouseClick(w.view.viewport(), Qt.LeftButton,
                                     Qt.NoModifier, point)
                    self.assertEqual(w.selected, {key})

    def test_mouse_selects_thin_flow(self):
        from AnyQt.QtTest import QTest
        w = self.widget
        self.send_and_wait(self.iris)
        w.show()
        w.controls.min_flow_size.setValue(1)
        thin = min(w.scene.flows.values(), key=lambda f: f.pen().widthF())
        self.assertLess(thin.pen().widthF(), 3)
        path = thin.path()
        # a point on the curve, away from the ends, not covered by a box
        for t in (0.5, 0.4, 0.6, 0.3, 0.7):
            point = path.pointAtPercent(t)
            item = w.scene.itemAt(point, w.view.transform())
            if item is thin:
                break
        else:
            self.skipTest("flow is covered by other flows")
        QTest.mouseClick(w.view.viewport(), Qt.LeftButton, Qt.NoModifier,
                         w.view.mapFromScene(point))
        self.assertEqual(w.selected, {thin.key})

    def test_selection_is_saved(self):
        w = self.widget
        self.send_and_wait(self.iris)
        w.scene.item_clicked.emit((3, 0), Qt.NoModifier)
        w.scene.item_clicked.emit((6, 2), Qt.ShiftModifier)
        expected = self.get_output(w.Outputs.selected_data)
        settings = w.settingsHandler.pack_data(w)
        self.assertEqual(self.saved_value(settings, "selection"), [(3, 0), (6, 2)])

        w2 = self.create_widget(OWKMeansFlow, stored_settings=settings)
        self.send_signal(w2.Inputs.data, None, widget=w2)  # not yet connected
        self.send_signal(w2.Inputs.data, self.iris, widget=w2)
        self.wait_until_finished(w2)
        self.assertEqual(w2.selected, {(3, 0), (6, 2)})
        self.assertGreaterEqual(w2.scene.boxes[(6, 2)].pen().widthF(), 3)
        out = self.get_output(w2.Outputs.selected_data, widget=w2)
        np.testing.assert_equal(out.ids, expected.ids)

        # selection applies only to this data
        self.send_and_wait(Table("housing"))
        self.send_signal(w2.Inputs.data, Table("housing"), widget=w2)
        self.wait_until_finished(w2)
        self.assertEqual(w2.selected, set())
        self.assertEqual(w2.selection, [])
        w2.onDeleteWidget()

    def test_mouse_selection(self):
        from AnyQt.QtTest import QTest
        w = self.widget
        self.send_and_wait(self.iris)
        w.show()
        view = w.view

        def click(key, modifiers=Qt.NoModifier):
            if key is None:  # empty space, below the boxes
                rect = w.scene.boxes[(2, 0)].rect()
                pos = view.mapFromScene(rect.left(), rect.top() + 220)
            else:
                pos = view.mapFromScene(w.scene.boxes[key].rect().center())
            QTest.mouseClick(view.viewport(), Qt.LeftButton, modifiers, pos)

        click((3, 0))
        click((5, 1), Qt.ShiftModifier)
        self.assertEqual(w.selected, {(3, 0), (5, 1)})
        click((3, 0), Qt.ControlModifier)
        self.assertEqual(w.selected, {(5, 1)})
        click(None)
        self.assertEqual(w.selected, set())

    def test_color_by_continuous(self):
        w = self.widget
        self.send_and_wait(self.iris)
        box = w.scene.boxes[(2, 0)]
        self.assertEqual(box.brush().color(), NO_COLOR)
        attr = self.iris.domain["petal length"]
        self.select_color_var(attr)
        self.assertIs(w.color_feature, attr)
        self.assertNotEqual(box.brush().color(), NO_COLOR)
        mean = np.mean(self.iris.get_column(attr)[w.labels[2] == 0])
        self.assertIn(f"Mean petal length: {mean:.2f}", box.toolTip())

    def test_color_by_discrete(self):
        w = self.widget
        heart = Table("heart_disease")
        self.send_and_wait(heart)
        attr = heart.domain["gender"]
        self.assertIn(attr.name, self.color_var_names())
        self.select_color_var(attr)
        box = w.scene.boxes[(2, 0)]
        self.assertTrue(box.brush().color().isValid())
        self.assertIn("Distribution of gender", box.toolTip())

    def test_categorical_palette(self):
        w = self.widget
        self.send_and_wait(self.iris)
        combo = self.visual_control(self.PALETTE)

        def colors():
            return [w.scene.boxes[(3, c)].brush().color().getRgb()[:3]
                    for c in range(3)]

        def expected(rgb):
            dist = [np.bincount(self.iris.Y[w.labels[3] == c].astype(int),
                                minlength=3) / np.sum(w.labels[3] == c)
                    for c in range(3)]
            return [tuple(np.round(d @ rgb).astype(int)) for d in dist]

        def legend_items():
            return w.scene.set_legend.call_args[0][0][0].items

        # no effect on numeric variables
        self.select_color_var(self.iris.domain["petal length"])
        before = colors()
        combo.setCurrentText("Dark")
        self.assertEqual(colors(), before)

        var = self.iris.domain.class_var
        self.select_color_var(var)
        with patch.object(w.scene, "set_legend", wraps=w.scene.set_legend):
            for name in ("Dark", "Glasbey", PALETTE_FROM_DATA):
                combo.setCurrentText(name)
                w._update_colors()
                rgb = var.colors if name == PALETTE_FROM_DATA \
                    else PALETTES[name].palette[:3]
                self.assertEqual(colors(), expected(rgb))
                self.assertEqual(
                    [(value, color.getRgb()[:3]) for value, color in legend_items()],
                    list(zip(var.values, map(tuple, rgb))))

        # by default, use colors of the variable, e.g. from widget Color
        new_var = var.copy()
        new_var.colors = np.array([[0, 0, 0], [90, 90, 90], [255, 255, 255]])
        self.send_and_wait(self.iris.transform(
            Domain(self.iris.domain.attributes, new_var)))
        self.assertEqual(colors(), expected(new_var.colors))

    def test_categorical_palette_many_values(self):
        w = self.widget
        for n_values in (0, 8, 9, 300):
            var = DiscreteVariable("x", values=[str(i) for i in range(n_values)])
            for w.palette in (PALETTE_FROM_DATA, *PALETTES):
                colors = w._value_colors(var)
                self.assertEqual(len(colors), n_values + 1)
                self.assertTrue(all(color.isValid() for color in colors))
                if w.palette != PALETTE_FROM_DATA and n_values < 256:
                    self.assertEqual(
                        len({color.rgb() for color in colors[:-1]}), n_values)

    def test_color_feature_is_remembered(self):
        w = self.widget
        self.send_and_wait(self.iris)
        attr = self.iris.domain["sepal width"]
        self.select_color_var(attr)
        self.send_and_wait(Table("housing"))
        self.assertIsNone(w.color_feature)
        self.send_and_wait(self.iris)
        self.assertEqual(w.color_feature, attr)
        selected = w.color_list.selectionModel().selectedRows()
        self.assertEqual(selected[0].data(Qt.DisplayRole), attr.name)

        settings = w.settingsHandler.pack_data(w)
        w2 = self.create_widget(OWKMeansFlow, stored_settings=settings)
        self.send_signal(w2.Inputs.data, self.iris, widget=w2)
        self.wait_until_finished(w2)
        self.assertEqual(w2.color_feature, attr)
        w2.onDeleteWidget()

    def test_settings_are_literals(self):
        # Workflows must be savable without pickle (no "Unsafe Contents")
        from orangecanvas.scheme.readwrite import literal_dumps
        w = self.widget
        self.send_and_wait(Table("heart_disease"))
        self.select_color_var(Table("heart_disease").domain["gender"])
        w.scene.item_clicked.emit((3, 1), Qt.NoModifier)
        literal_dumps(w.settingsHandler.pack_data(w))

    def test_order_by_relevance(self):
        w = self.widget
        heart = Table("heart_disease")
        self.send_and_wait(heart)
        class_name = heart.domain.class_var.name
        domain_order = [class_name] + [a.name for a in heart.domain.attributes]
        self.assertEqual(self.color_var_names(), domain_order)
        attr = heart.domain["age"]
        self.select_color_var(attr)

        w.controls.order_color_by_relevance.setChecked(True)
        scores = kmf.feature_relevance(heart, heart.domain.attributes, w.labels[8])
        # class variable stays first; features are ordered within their group
        self.assertEqual(self.color_var_names()[:2],
                         [class_name,
                          heart.domain.attributes[np.argmax(scores)].name])
        self.assertEqual(sorted(self.color_var_names()), sorted(domain_order))
        self.assertIs(w.color_feature, attr)

        self.set_k(k_max=5)  # selection is kept after reordering
        self.assertIs(w.color_feature, attr)
        selected = w.color_list.selectionModel().selectedRows()
        self.assertEqual(selected[0].data(Qt.DisplayRole), attr.name)

        self.send_and_wait(self.iris)  # different number of features
        self.assertFalse(w.Error.clustering_failed.is_shown())

        w.controls.order_color_by_relevance.setChecked(False)
        self.assertEqual(self.color_var_names(),
                         [self.iris.domain.class_var.name]
                         + [a.name for a in self.iris.domain.attributes])

    def test_color_by_class_and_metas(self):
        from Orange.data import Domain, StringVariable
        w = self.widget
        iris = self.iris
        domain = iris.domain
        # class and petal width as metas, plus a string meta that is skipped
        data = iris.transform(Domain(
            domain.attributes[:3], domain.class_var,
            [domain.attributes[3], StringVariable("name")]))
        with data.unlocked(data.metas):
            data.metas[:, 1] = "x"
        self.send_and_wait(data)
        self.assertEqual(
            self.color_var_names(),
            ["iris", "sepal length", "sepal width", "petal length", "petal width"])
        separators = [i for i, v in enumerate(w.color_vars)
                      if not isinstance(v, Variable) and v is not None]
        self.assertEqual(len(separators), 3)

        # coloring by class and meta works, also with ordering by relevance
        for var in (domain.class_var, domain.attributes[3]):
            self.select_color_var(var)
            self.assertIs(w.color_feature, var)
            colors = {box.brush().color().rgb() for box in w.scene.boxes.values()}
            self.assertGreater(len(colors), 1)
        w.controls.order_color_by_relevance.setChecked(True)
        self.assertIs(w.color_feature, domain.attributes[3])
        self.assertEqual(self.color_var_names()[0], "iris")

    def test_cluster_box_pens(self):
        box = ClusterBoxItem((2, 0), QRectF(0, 0, 40, 20))
        box.set_fill_color(QColor(200, 200, 200))
        box.hoverEnterEvent(None)
        self.assertEqual(box.pen().style(), Qt.DashLine)
        box.hoverLeaveEvent(None)
        self.assertEqual(box.pen().style(), Qt.SolidLine)
        box.set_selected(True)
        self.assertEqual(box.pen().style(), Qt.SolidLine)
        self.assertGreaterEqual(box.pen().widthF(), 3)

    def test_flow_hover(self):
        self.send_and_wait(self.iris)
        flow: FlowPathItem = next(iter(self.widget.scene.flows.values()))
        width = flow.pen().widthF()
        flow.hoverEnterEvent(None)
        self.assertGreater(flow.pen().widthF(), width)
        flow.hoverLeaveEvent(None)
        self.assertEqual(flow.pen().widthF(), width)

    def test_save_image(self):
        from orangewidget.io import PngFormat, SvgFormat
        w = self.widget
        self.assertEqual(w.graph_name, "scene")
        self.send_and_wait(self.iris)
        with tempfile.TemporaryDirectory() as tmp:
            for fmt, name in ((PngFormat, "flow.png"), (SvgFormat, "flow.svg")):
                filename = os.path.join(tmp, name)
                fmt.write(filename, getattr(w, w.graph_name))
                self.assertGreater(os.path.getsize(filename), 1000)

    def visual_key(self, box, label, param):
        dlg_settings = self.widget._initial_visual_settings()
        self.assertIn(param, dlg_settings[box][label])
        return box, label, param

    def test_visual_settings(self):
        from Orange.widgets.visualize.utils.customizableplot import Updater
        from AnyQt.QtWidgets import QGraphicsTextItem
        w = self.widget
        self.send_and_wait(self.iris)
        self.select_color_var(self.iris.domain["petal length"])
        scene = w.scene

        def texts():
            return {item.toPlainText(): item for item in scene.items()
                    if isinstance(item, QGraphicsTextItem)}

        top = min(box.rect().top() for box in scene.boxes.values())

        # title
        w.set_visual_settings(self.visual_key("Annotations", "Title", "Title"),
                              "Iris clusters")
        self.assertIn("Iris clusters", texts())
        self.assertGreater(min(box.rect().top() for box in scene.boxes.values()), top)

        # fonts
        w.set_visual_settings(
            self.visual_key("Fonts", "Column labels", Updater.SIZE_LABEL), 20)
        w.set_visual_settings(
            self.visual_key("Fonts", "Column labels", Updater.IS_ITALIC_LABEL), True)
        w.set_visual_settings(
            self.visual_key("Fonts", "Title", Updater.SIZE_LABEL), 24)
        label = texts()["K=2"]
        self.assertEqual(label.font().pointSize(), 20)
        self.assertTrue(label.font().italic())
        self.assertEqual(texts()["Iris clusters"].font().pointSize(), 24)

        # color map
        box = scene.boxes[(2, 0)]
        before = box.brush().color().rgb()
        w.set_visual_settings(
            self.visual_key(*self.COLOR_MAP), "Viridis")
        self.assertNotEqual(scene.boxes[(2, 0)].brush().color().rgb(), before)

        # flow opacity
        w.set_visual_settings(
            self.visual_key("Colors", "Flow opacity", Updater.ALPHA_LABEL), 200)
        flow = next(iter(scene.flows.values()))
        self.assertEqual(flow.pen().color().alpha(), 200)

        # settings are saved (as literals) and restored
        from orangecanvas.scheme.readwrite import literal_dumps
        settings = w.settingsHandler.pack_data(w)
        literal_dumps(settings)
        w2 = self.create_widget(OWKMeansFlow, stored_settings=settings)
        self.send_signal(w2.Inputs.data, self.iris, widget=w2)
        self.wait_until_finished(w2)
        self.assertEqual(w2.scene.title, "Iris clusters")
        self.assertEqual(w2.color_map, "Viridis")
        self.assertEqual(
            next(iter(w2.scene.flows.values())).pen().color().alpha(), 200)
        w2.onDeleteWidget()

    def test_subset(self):
        from AnyQt.QtWidgets import QGraphicsTextItem
        w = self.widget
        iris = self.iris
        subset = iris[::3]
        self.send_signal(w.Inputs.data_subset, subset)  # before data
        self.assertIsNone(w.subset_mask)
        self.send_and_wait(iris)
        mask = np.zeros(len(iris), dtype=bool)
        mask[::3] = True
        np.testing.assert_equal(w.subset_mask, mask)
        self.assertFalse(w.Warning.subset_independent.is_shown())
        self.assertFalse(w.Warning.subset_not_subset.is_shown())

        # boxes: fraction of subset instances
        for (k, c), box in w.scene.boxes.items():
            in_cluster = w.labels[k] == c
            self.assertAlmostEqual(box.subset_fraction,
                                   mask[in_cluster].sum() / in_cluster.sum())
            self.assertIn(f"Subset: {mask[in_cluster].sum()} of {box.size}",
                          box.toolTip())
        # flows: strand width proportional to subset instances in flow
        for (k, i, k1, j), flow in w.scene.flows.items():
            count = (mask & (w.labels[k] == i) & (w.labels[k1] == j)).sum()
            self.assertIn(f"Subset: {count}", flow.toolTip())
            if count:
                self.assertGreater(flow._subset_width, 0)
                self.assertLessEqual(flow._subset_width, flow._width)
            else:
                self.assertEqual(flow._subset_width, 0)

        texts = {item.toPlainText() for item in w.scene.items()
                 if isinstance(item, QGraphicsTextItem)}
        self.assertIn("Data subset", texts)

        # selection and outputs are not affected
        w.scene.item_clicked.emit((2, 0), Qt.NoModifier)
        self.assertEqual(len(self.get_output(w.Outputs.selected_data)),
                         (w.labels[2] == 0).sum())

        # survives redraw and color change
        w.controls.show_silhouette.setChecked(True)
        self.select_color_var(iris.domain["petal length"])
        self.assertIsNotNone(w.scene.boxes[(2, 0)].subset_fraction)
        w.send_report()

        # removing subset
        self.send_signal(w.Inputs.data_subset, None)
        self.assertIsNone(w.subset_mask)
        self.assertTrue(all(box.subset_fraction is None
                            for box in w.scene.boxes.values()))
        self.assertTrue(all(flow._subset_width == 0
                            for flow in w.scene.flows.values()))
        self.assertNotIn("Subset", w.scene.boxes[(2, 0)].toolTip())

    def test_subset_warnings(self):
        w = self.widget
        iris = self.iris
        self.send_and_wait(iris[:100])
        self.send_signal(w.Inputs.data_subset, iris[90:110])
        self.assertTrue(w.Warning.subset_not_subset.is_shown())
        self.assertEqual(w.subset_mask.sum(), 10)

        self.send_signal(w.Inputs.data_subset, iris[120:])
        self.assertTrue(w.Warning.subset_independent.is_shown())
        self.assertFalse(w.Warning.subset_not_subset.is_shown())
        self.assertIsNone(w.subset_mask)

        # same values, different instances (ids)
        self.send_signal(w.Inputs.data_subset, Table.from_numpy(
            iris.domain, iris.X[:10], iris.Y[:10]))
        self.assertTrue(w.Warning.subset_independent.is_shown())

        # warnings survive reclustering, and are cleared with data removal
        self.set_k(k_max=10)
        self.assertTrue(w.Warning.subset_independent.is_shown())
        self.send_signal(w.Inputs.data, None)
        self.assertFalse(w.Warning.subset_independent.is_shown())

    def test_subset_box_paint(self):
        from AnyQt.QtGui import QImage, QPainter

        def paint(color):
            box = ClusterBoxItem((2, 0), QRectF(0, 0, 40, 100), 10)
            box.set_fill_color(color)
            box.setPen(color)
            box.set_subset_fraction(0.3)
            image = QImage(40, 100, QImage.Format_RGB32)
            image.fill(Qt.white)
            painter = QPainter(image)
            box.paint(painter, None)
            painter.end()
            return [[QColor(image.pixel(x, y)).getRgb()[:3] for x in range(2, 38)]
                    for y in range(100)]

        # dark fill: white hatch at the bottom 30%, plain fill above
        pixels = paint(QColor(0, 0, 160))
        self.assertTrue(all(p == (0, 0, 160) for row in pixels[2:68] for p in row))
        hatched = [p for row in pixels[72:98] for p in row]
        self.assertTrue(any(p[0] > 200 for p in hatched))
        self.assertTrue(any(p == (0, 0, 160) for p in hatched))
        # light fill: dark hatch
        pixels = paint(QColor(240, 240, 200))
        self.assertTrue(any(p[0] < 100 for row in pixels[72:98] for p in row))

    def test_legend(self):
        from AnyQt.QtWidgets import QGraphicsTextItem
        w = self.widget
        self.assertTrue(w.show_legend)
        self.send_and_wait(self.iris)
        scene = w.scene

        def texts():
            return {item.toPlainText() for item in scene.items()
                    if isinstance(item, QGraphicsTextItem)}

        bottom = max(box.rect().bottom() for box in scene.boxes.values())

        def legend_below():
            self.assertTrue(scene._legend_items)
            self.assertTrue(all(item.sceneBoundingRect().top() > bottom
                                for item in scene._legend_items))
            self.assertGreaterEqual(
                scene.sceneRect().bottom(),
                max(item.sceneBoundingRect().bottom()
                    for item in scene._legend_items))

        # no color, no legend
        self.assertFalse(scene._legend_items)

        self.select_color_var(self.iris.domain["petal length"])
        legend_below()
        self.assertIn("Mean petal length", texts())

        self.select_color_var(SILHOUETTE)
        legend_below()
        self.assertIn("Silhouette", texts())

        heart = Table("heart_disease")
        self.send_and_wait(heart)
        bottom = max(box.rect().bottom() for box in scene.boxes.values())
        var = heart.domain["chest pain"]
        self.select_color_var(var)
        legend_below()
        self.assertTrue({"chest pain", *var.values} <= texts())

        w.controls.show_legend.setChecked(False)
        self.assertFalse(scene._legend_items)
        self.assertNotIn("chest pain", texts())
        w.controls.show_legend.setChecked(True)
        self.assertIn("chest pain", texts())

        # legend survives redraws
        w.controls.show_silhouette.setChecked(True)
        self.assertIn("chest pain", texts())

    def test_silhouette_display(self):
        from AnyQt.QtWidgets import QGraphicsTextItem
        w = self.widget
        self.assertFalse(w.show_silhouette)
        self.send_and_wait(self.iris)
        self.assertEqual(sorted(w.silhouettes), list(range(2, 9)))

        def texts():
            return {item.toPlainText(): item for item in w.scene.items()
                    if isinstance(item, QGraphicsTextItem)}

        score = f"{w.silhouettes[2]:.2f}"
        self.assertNotIn(score, texts())
        self.assertTrue(texts()["K=2"].font().bold())
        top = min(box.rect().top() for box in w.scene.boxes.values())

        w.controls.show_silhouette.setChecked(True)
        item = texts()[score]
        label = texts()["K=2"]
        self.assertLess(item.font().pointSizeF(), label.font().pointSizeF())
        self.assertGreater(item.y(), label.y())
        self.assertGreater(min(box.rect().top() for box in w.scene.boxes.values()),
                           top)

        # scores are computed with clusterings and cached with them
        self.set_k(k_max=10)
        self.assertEqual(sorted(w.silhouettes), list(range(2, 11)))
        self.assertIn(f"{w.silhouettes[10]:.2f}", texts())
        self.send_and_wait(Table("housing"))
        self.assertEqual(sorted(w.silhouettes), list(range(2, 9)))
        w.controls.show_silhouette.setChecked(True)
        self.assertIn(f"{w.silhouettes[2]:.2f}", texts())

    def test_color_by_silhouette(self):
        w = self.widget
        self.send_and_wait(self.iris)
        self.assertIs(w.color_vars[1], SILHOUETTE)
        self.select_color_var(SILHOUETTE)
        self.assertTrue(w.color_by_silhouette)
        self.assertEqual(w.color_feature_name, "")
        for k in w.labels:
            for c in range(k):
                box = w.scene.boxes[(k, c)]
                self.assertNotEqual(box.brush().color().rgb(), NO_COLOR.rgb())
                self.assertIn(
                    f"Silhouette: {w.cluster_silhouettes[k][c]:.2f}", box.toolTip())
        # better clusters are colored differently
        k = 3
        scores = w.cluster_silhouettes[k]
        best, worst = (k, int(np.argmax(scores))), (k, int(np.argmin(scores)))
        self.assertNotEqual(w.scene.boxes[best].brush().color().rgb(),
                            w.scene.boxes[worst].brush().color().rgb())

        # a data feature with the same name is a different item
        domain = Domain([ContinuousVariable("Silhouette"),
                         ContinuousVariable("x")])
        data = Table.from_numpy(domain, np.random.RandomState(0).random((50, 2)))
        self.send_and_wait(data)
        self.assertIsNone(w.color_feature)
        self.select_color_var(SILHOUETTE)
        self.assertIs(w.color_feature, SILHOUETTE)
        self.select_color_var(data.domain["Silhouette"])
        self.assertIsNot(w.color_feature, SILHOUETTE)
        self.assertFalse(w.color_by_silhouette)
        self.assertEqual(w.color_feature_name, "Silhouette")

        # ... also when restored
        self.send_and_wait(self.iris)
        self.assertIs(w.color_feature, SILHOUETTE)
        self.send_and_wait(data)
        self.assertEqual(w.color_feature, data.domain["Silhouette"])
        self.assertIsNot(w.color_feature, SILHOUETTE)

        # remembered in saved settings
        settings = w.settingsHandler.pack_data(w)
        from orangecanvas.scheme.readwrite import literal_dumps
        literal_dumps(settings)
        w2 = self.create_widget(OWKMeansFlow, stored_settings=settings)
        self.send_signal(w2.Inputs.data, self.iris, widget=w2)
        self.wait_until_finished(w2)
        self.assertIs(w2.color_feature, SILHOUETTE)
        selected = w2.color_list.selectionModel().selectedRows()
        self.assertEqual(selected[0].data(Qt.DisplayRole), "Silhouette")
        w2.onDeleteWidget()

        # not offered for data that can't be clustered
        domain = Domain([], DiscreteVariable("y", values=("a", "b")))
        self.send_and_wait(Table(domain, np.empty((20, 0)), np.zeros(20)))
        self.assertNotIn(SILHOUETTE, w.color_vars)
        self.assertIsNone(w.color_feature)

    # Settings that depend on data

    DEFAULTS = {
        "k_min": 2, "k_max": 8, "min_flow_size": 10,
        "bar_height_percent": 100, "spacing_percent": 100,
        "order_color_by_relevance": False, "show_silhouette": False,
        "show_legend": True, "color_feature_name": "",
        "color_by_silhouette": False, "visual_settings": {}, "selection": []}
    TITLE = ("Annotations", "Title", "Title")
    COLOR_MAP = ("Colors", "Numeric color map", "Numeric color map")
    PALETTE = ("Colors", "Categorical palette", "Categorical palette")

    def visual_control(self, key, widget=None):
        dlg = (widget or self.widget)._visual_settings_dlg
        return dlg._SettingsDialog__controls[key][0]

    def change_settings(self):
        """Change all settings with controls; return their values"""
        w = self.widget
        self.set_k(11, 13)
        for name, value in (("min_flow_size", 3), ("bar_height_percent", 150),
                            ("spacing_percent", 80)):
            getattr(w.controls, name).setValue(value)
        for name in ("order_color_by_relevance", "show_silhouette", "show_legend"):
            getattr(w.controls, name).click()
        self.select_color_var(w.data.domain.attributes[1])
        self.visual_control(self.TITLE).setText("Foo")
        self.visual_control(self.COLOR_MAP).setCurrentText("Viridis")
        self.visual_control(self.PALETTE).setCurrentText("Dark")
        w.scene.item_clicked.emit((12, 3), Qt.NoModifier)
        w.scene.item_clicked.emit((11, 1), Qt.ShiftModifier)
        return {
            "k_min": 11, "k_max": 13, "min_flow_size": 3,
            "bar_height_percent": 150, "spacing_percent": 80,
            "order_color_by_relevance": True, "show_silhouette": True,
            "show_legend": False,
            "color_feature_name": w.data.domain.attributes[1].name,
            "color_by_silhouette": False,
            "visual_settings": {self.TITLE: "Foo", self.COLOR_MAP: "Viridis",
                                self.PALETTE: "Dark"},
            "selection": [(11, 1), (12, 3)]}

    def assert_settings(self, expected, widget=None):
        """Check the values of settings, the controls and the diagram"""
        w = widget or self.widget
        self.assertEqual({name: getattr(w, name) for name in expected}, expected)
        for name in ("k_min", "k_max", "min_flow_size",
                     "bar_height_percent", "spacing_percent"):
            self.assertEqual(getattr(w.controls, name).value(), expected[name])
        for name in ("order_color_by_relevance", "show_silhouette", "show_legend"):
            self.assertEqual(
                getattr(w.controls, name).isChecked(), expected[name])
        visual = expected["visual_settings"]
        title = visual.get(self.TITLE, "")
        color_map = visual.get(self.COLOR_MAP, DEFAULT_COLOR_MAP)
        self.assertEqual(w.scene.title, title)
        self.assertEqual(self.visual_control(self.TITLE, w).text(), title)
        self.assertEqual(w.color_map, color_map)
        self.assertEqual(
            self.visual_control(self.COLOR_MAP, w).currentText(), color_map)
        palette = visual.get(self.PALETTE, PALETTE_FROM_DATA)
        self.assertEqual(w.palette, palette)
        self.assertEqual(
            self.visual_control(self.PALETTE, w).currentText(), palette)
        if w.data is None:
            return

        self.assertEqual(
            sorted(w.labels), list(range(expected["k_min"], expected["k_max"] + 1)))
        self.assertEqual(w.selected, set(expected["selection"]))
        name = expected["color_feature_name"]
        if name:
            self.assertEqual(w.color_feature, w.data.domain[name])
            selected = w.color_list.selectionModel().selectedRows()
            self.assertEqual([row.data(Qt.DisplayRole) for row in selected], [name])
        else:
            self.assertIs(w.color_feature,
                          SILHOUETTE if expected["color_by_silhouette"] else None)
        mask = np.zeros(len(w.data), dtype=bool)
        for k, c in expected["selection"]:
            mask |= w.labels[k] == c
        out = self.get_output(w.Outputs.selected_data, widget=w)
        if mask.any():
            np.testing.assert_equal(out.ids, w.data.ids[mask])
        else:
            self.assertIsNone(out)

    def test_all_settings_are_context_settings(self):
        settings = OWKMeansFlow.settingsHandler.provider.settings
        context = {name: setting.default for name, setting in settings.items()
                   if isinstance(setting, ContextSetting)}
        self.assertIsNone(context.pop("selection_checksum"))
        self.assertEqual(context, self.DEFAULTS)
        own = {name for name in settings if name in vars(OWKMeansFlow)}
        self.assertEqual(
            own, set(context) | {"selection_checksum", "legacy_settings"})

    def test_settings_depend_on_data(self):
        w = self.widget
        housing = Table("housing")
        self.send_and_wait(self.iris)
        self.assert_settings(self.DEFAULTS)
        iris_settings = self.change_settings()
        self.assertEqual(set(iris_settings), set(self.DEFAULTS))
        self.assert_settings(iris_settings)

        # unseen data: defaults
        self.send_and_wait(housing)
        self.assert_settings(self.DEFAULTS)
        self.set_k(3, 5)
        self.select_color_var(SILHOUETTE)
        w.scene.item_clicked.emit((4, 2), Qt.NoModifier)
        self.visual_control(self.TITLE).setText("Bar")
        housing_settings = {
            **self.DEFAULTS, "k_min": 3, "k_max": 5, "color_by_silhouette": True,
            "selection": [(4, 2)], "visual_settings": {self.TITLE: "Bar"}}
        self.assert_settings(housing_settings)

        # known data
        for _ in range(2):
            self.send_and_wait(self.iris)
            self.assert_settings(iris_settings)
            self.send_and_wait(housing)
            self.assert_settings(housing_settings)

        # defaults were not changed
        self.send_and_wait(Table("heart_disease"))
        self.assert_settings(self.DEFAULTS)

    def test_settings_without_data(self):
        self.send_and_wait(self.iris)
        settings = self.change_settings()
        self.send_and_wait(None)
        self.assert_settings(self.DEFAULTS)
        self.send_and_wait(self.iris)
        self.assert_settings(settings)

    def test_similar_domain_is_unseen(self):
        self.send_and_wait(self.iris)
        self.change_settings()
        attrs = self.iris.domain.attributes
        for domain in (
                Domain(attrs[:3], self.iris.domain.class_var),
                Domain(attrs[::-1], self.iris.domain.class_var),
                Domain(attrs, None),
                Domain(attrs, self.iris.domain.class_var,
                       [ContinuousVariable("foo")])):
            self.send_and_wait(self.iris.transform(domain))
            self.assert_settings(self.DEFAULTS)

    def test_same_domain_different_data(self):
        self.send_and_wait(self.iris)
        settings = self.change_settings()
        # the same data from another source
        self.send_and_wait(Table.from_numpy(
            self.iris.domain, self.iris.X.copy(), self.iris.Y.copy()))
        self.assert_settings(settings)
        # other instances: clusters are not the same
        self.send_and_wait(self.iris[::2])
        self.assert_settings({**settings, "selection": []})

    def test_features_checksum(self):
        data = self.iris
        checksum = features_checksum(data)
        self.assertEqual(features_checksum(data.copy()), checksum)
        self.assertNotEqual(features_checksum(data[:-1]), checksum)
        self.assertNotEqual(features_checksum(data[::-1]), checksum)
        sparse = data.to_sparse()
        self.assertEqual(features_checksum(sparse),
                         features_checksum(data.to_sparse()))
        self.assertNotEqual(features_checksum(sparse),
                            features_checksum(data[:-1].to_sparse()))

    def test_sparse_data_restores_selection(self):
        w = self.widget
        sparse = self.iris.to_sparse()
        self.send_and_wait(sparse)
        w.scene.item_clicked.emit((3, 1), Qt.NoModifier)
        self.send_and_wait(Table("housing"))
        self.send_and_wait(sparse)
        self.assertEqual(w.selected, {(3, 1)})

    def test_change_data_while_clustering(self):
        self.send_and_wait(self.iris)
        settings = self.change_settings()
        # data is replaced before the restored selection is applied
        self.send_signal(self.widget.Inputs.data, Table("housing"))
        self.send_signal(self.widget.Inputs.data, self.iris)
        self.send_signal(self.widget.Inputs.data, Table("housing"))
        self.send_and_wait(self.iris)
        self.assert_settings(settings)

        # ... or the workflow is saved
        self.send_signal(self.widget.Inputs.data, Table("housing"))
        self.send_signal(self.widget.Inputs.data, self.iris)
        stored = self.widget.settingsHandler.pack_data(self.widget)
        self.assertEqual(
            self.saved_value(stored, "selection"), settings["selection"])
        self.wait_until_finished()

    def test_restoring_clusters_once(self):
        w = self.widget
        self.send_and_wait(self.iris)
        self.change_settings()
        self.send_and_wait(Table("housing"))
        with patch.object(w, "start", wraps=w.start) as start:
            self.send_and_wait(self.iris)
            start.assert_called_once()
            self.assertEqual(start.call_args[0][-1], [11, 12, 13])

    def test_contexts_in_saved_workflow(self):
        from orangecanvas.scheme.readwrite import literal_dumps, literal_loads
        w = self.widget
        housing = Table("housing")
        self.send_and_wait(self.iris)
        iris_settings = self.change_settings()
        self.send_and_wait(housing)
        self.set_k(3, 5)
        self.visual_control(self.TITLE).setText("Bar")
        housing_settings = {**self.DEFAULTS, "k_min": 3, "k_max": 5,
                            "visual_settings": {self.TITLE: "Bar"}}

        packed = w.settingsHandler.pack_data(w)
        self.assertEqual(len(packed["context_settings"]), 2)
        stored = literal_loads(literal_dumps(packed))
        # saving does not affect the widget
        self.assert_settings(housing_settings)
        self.set_k(4, 6)
        self.assertEqual(self.saved_value(packed, "k_min"), 3)

        w2 = self.create_widget(OWKMeansFlow, stored_settings=stored)
        self.assert_settings(self.DEFAULTS, w2)
        for data, settings in ((self.iris, iris_settings),
                               (Table("heart_disease"), self.DEFAULTS),
                               (housing, housing_settings),
                               (self.iris, iris_settings)):
            self.send_signal(w2.Inputs.data, data, widget=w2)
            self.wait_until_finished(w2)
            self.assert_settings(settings, w2)
        w2.onDeleteWidget()

    def test_contexts_in_new_widget(self):
        # As in other widgets, new widgets know contexts from removed widgets,
        # except for settings that are saved only with the workflow
        w = self.widget
        w2 = self.create_widget(OWKMeansFlow)
        with tempfile.TemporaryDirectory() as tmp:
            filename = os.path.join(tmp, "settings.pickle")
            for handler in (w.settingsHandler, w2.settingsHandler):
                handler._get_settings_filename = lambda: filename
            self.send_and_wait(self.iris)
            settings = self.change_settings()
            w.saveSettings()
            w2.settingsHandler.read_defaults()
        for data, expected in (
                (Table("housing"), self.DEFAULTS),
                (self.iris, {**settings, "selection": [], "visual_settings": {}})):
            self.send_signal(w2.Inputs.data, data, widget=w2)
            self.wait_until_finished(w2)
            self.assert_settings(expected, w2)
        w2.onDeleteWidget()

    def test_reset_restored_visual_settings(self):
        from AnyQt.QtWidgets import QDialogButtonBox
        w = self.widget
        self.send_and_wait(self.iris)
        settings = self.change_settings()
        stored = w.settingsHandler.pack_data(w)
        w = self.create_widget(OWKMeansFlow, stored_settings=stored)
        self.send_signal(w.Inputs.data, self.iris, widget=w)
        self.wait_until_finished(w)
        self.assert_settings(settings, w)
        buttons = w._visual_settings_dlg.findChild(QDialogButtonBox)
        buttons.button(QDialogButtonBox.Reset).click()
        self.assertEqual(w.scene.title, "")
        self.assertEqual(w.color_map, DEFAULT_COLOR_MAP)
        self.assertEqual(w.palette, PALETTE_FROM_DATA)
        w.onDeleteWidget()

    def test_unavailable_font(self):
        w = self.widget
        self.send_and_wait(self.iris)
        key = ("Fonts", "Font family", "Font family")
        w.visual_settings = {key: "No such font", self.TITLE: "Foo"}
        self.send_and_wait(Table("housing"))
        self.send_and_wait(self.iris)
        self.assertEqual(w.scene.title, "Foo")
        self.assertEqual(w.scene.font_family, w._visual_defaults[key])

    def test_migrate_settings(self):
        legacy = {
            "k_min": 3, "k_max": 6, "min_flow_size": 5,
            "bar_height_percent": 150, "spacing_percent": 80,
            "order_color_by_relevance": True, "show_silhouette": True,
            "show_legend": False, "color_feature_name": "petal width",
            "color_by_silhouette": False, "selection": [(4, 1), (6, 2)],
            "visual_settings": {self.TITLE: "Foo", self.COLOR_MAP: "Viridis"}}
        self.assertEqual(set(legacy), set(self.DEFAULTS))
        stored = {**legacy, "controlAreaVisible": False, "__version__": 1,
                  "visual_settings": {  # name of color map was changed
                      self.TITLE: "Foo",
                      ("Colors", "Color map", "Color map"): "Viridis"}}

        # saved again before it receives any data
        w = self.create_widget(OWKMeansFlow, stored_settings=stored)
        self.assertFalse(w.controlAreaVisible)
        stored = w.settingsHandler.pack_data(w)
        w.onDeleteWidget()

        w = self.create_widget(OWKMeansFlow, stored_settings=stored)
        self.send_signal(w.Inputs.data, None, widget=w)
        for data, settings in ((self.iris, legacy),
                               (Table("housing"), self.DEFAULTS),
                               (self.iris, legacy)):
            self.send_signal(w.Inputs.data, data, widget=w)
            self.wait_until_finished(w)
            self.assert_settings(settings, w)
        self.assertEqual(w.legacy_settings, {})
        w.onDeleteWidget()

    def test_send_report(self):
        self.widget.send_report()
        self.send_and_wait(self.iris)
        self.widget.send_report()


if __name__ == "__main__":
    unittest.main()
