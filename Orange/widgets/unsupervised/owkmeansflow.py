# pylint: disable=too-many-lines,too-many-instance-attributes
"""
k-Means Flow widget: k-means clusterings for a range of k, shown as columns
of cluster boxes connected by flows of instances that move between clusters.

Computation is in Orange.clustering.kmeansflow.
"""
import copy
import zlib
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple, Union

import numpy as np
import scipy.sparse as sp
import matplotlib

from AnyQt.QtCore import Qt, QLineF, QPointF, QRectF, QSize, pyqtSignal as Signal
from AnyQt.QtGui import (
    QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath,
    QPainterPathStroker, QPen,
)
from AnyQt.QtWidgets import (
    QGraphicsItem, QGraphicsPathItem, QGraphicsRectItem, QGraphicsTextItem,
    QGraphicsView,
    QSizePolicy,
)

from orangewidget.utils.itemmodels import LabelledSeparator, SeparatedListDelegate
from orangewidget.utils.listview import ListViewFilter
from orangewidget.utils.visual_settings_dlg import (
    KeyType, ValueType, VisualSettingsDialog,
)

from Orange.clustering import kmeansflow as kmf
from Orange.clustering.kmeansflow import Labels
from Orange.data import ContinuousVariable, DiscreteVariable, Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import (
    Context, ContextSetting, PerfectDomainContextHandler, Setting,
)
from Orange.widgets.utils.colorpalettes import (
    ContinuousPalettes, DiscretePalettes, Glasbey,
)
from Orange.widgets.utils.annotated_data import (
    ANNOTATED_DATA_SIGNAL_NAME, create_annotated_table,
)
from Orange.widgets.utils.concurrent import ConcurrentWidgetMixin, TaskState
from Orange.widgets.utils.graphicsscene import GraphicsScene
from Orange.widgets.utils.itemmodels import VariableListModel, signal_blocking
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.utils.customizableplot import (
    Updater, available_font_families, default_font_family,
)
from Orange.widgets.widget import Input, Msg, Output, OWWidget

# Selectable items: boxes are (k, cluster), flows are (k, cluster, k', cluster')
Key = Tuple[int, ...]

_RDYLBU = matplotlib.colormaps["RdYlBu_r"]
# Color maps for numeric features: name -> function mapping values in [0, 1]
# to an (n, 3) array of RGB bytes
COLOR_MAPS = {
    "Blue-Yellow-Red": lambda x: _RDYLBU(x, bytes=True)[:, :3],
    **{palette.friendly_name:
       lambda x, palette=palette: palette.values_to_colors(x, 0, 1)
       for palette in ContinuousPalettes.values()}
}
DEFAULT_COLOR_MAP = "Blue-Yellow-Red"
# Palettes for categorical features; by default, use colors of the variable
PALETTE_FROM_DATA = "From data"
PALETTES = {palette.friendly_name: palette
            for palette in DiscretePalettes.values()}
NO_COLOR = QColor(200, 200, 200)
FLOW_COLOR = QColor(150, 150, 150)


class SilhouetteVariable(ContinuousVariable):
    """
    Pseudo-variable for coloring clusters by their silhouette scores. A
    separate class, so it never equals a data feature with the same name.
    """


SILHOUETTE = SilhouetteVariable("Silhouette")
FLOW_ALPHA = 80
FLOW_HOVER_COLOR = QColor(255, 165, 0, 180)
FLOW_SELECTED_COLOR = QColor(255, 165, 0, 220)
BOX_PEN = QPen(QColor(128, 128, 128), 1)
BOX_HOVER_PEN = QPen(QColor(80, 80, 80), 2, Qt.DashLine)
BOX_SELECTED_PEN = QPen(QColor(255, 165, 0), 4)
# With a data subset, the part of a box with subset instances is hatched;
# hatching (unlike shades of color) is visible also to color-blind users
HATCH_SPACING = 5
HATCH_WIDTH = 1.2
SUBSET_FLOW_COLOR = QColor(70, 70, 70, 160)


def hatch_color(color: QColor) -> QColor:
    """Dark hatch on light colors, white on dark ones, for contrast"""
    luminance = (0.299 * color.red() + 0.587 * color.green()
                 + 0.114 * color.blue()) / 255
    return QColor(40, 40, 40) if luminance > 0.55 else QColor(255, 255, 255)


def paint_hatch(painter: QPainter, rect: QRectF, color: QColor):
    """Diagonal lines over `rect`, contrasting with fill `color`"""
    if rect.height() <= 0 or rect.width() <= 0:
        return
    painter.save()
    painter.setClipRect(rect, Qt.IntersectClip)
    pen = QPen(hatch_color(color), HATCH_WIDTH)
    pen.setCapStyle(Qt.FlatCap)
    painter.setPen(pen)
    height = rect.height()
    x = rect.left() - height
    while x < rect.right():
        painter.drawLine(QPointF(x, rect.bottom()), QPointF(x + height, rect.top()))
        x += HATCH_SPACING
    painter.restore()


class ContinuousLegend(NamedTuple):
    """Color scale from `vmin` to `vmax`; `colors` is an (n, 3) array of RGB
    bytes, evenly spaced along the scale."""
    title: str
    vmin: float
    vmax: float
    colors: np.ndarray


class DiscreteLegend(NamedTuple):
    title: str
    items: List[Tuple[str, QColor]]
    hatched: Tuple[bool, ...] = ()  # which items' swatches are hatched


Legend = Union[ContinuousLegend, DiscreteLegend]


class ClusterBoxItem(QGraphicsRectItem):
    def __init__(self, key: Key, rect: QRectF, size: int = 0):
        super().__init__(rect)
        self.key = key
        self.size = size  # number of instances in the cluster
        # Proportion of cluster's instances in data subset; None if no subset
        self.subset_fraction: Optional[float] = None
        self._selected = False
        self._hovered = False
        self.setAcceptHoverEvents(True)
        self._update_pen()

    def set_fill_color(self, color: QColor):
        self.setBrush(QBrush(color))

    def set_subset_fraction(self, fraction: Optional[float]):
        self.subset_fraction = fraction
        self.update()

    def paint(self, painter, option, widget=None):
        # pylint: disable=unused-argument
        rect = self.rect()
        color = self.brush().color()
        fraction = self.subset_fraction
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRect(rect)
        if fraction:  # subset part at the bottom is hatched
            top = rect.bottom() - rect.height() * fraction
            paint_hatch(painter, QRectF(rect.left(), top, rect.width(),
                                        rect.bottom() - top), color)
            if fraction < 1:  # line marking the level
                painter.setPen(QPen(hatch_color(color), 1))
                painter.drawLine(QPointF(rect.left(), top),
                                 QPointF(rect.right(), top))
        painter.setPen(self.pen())
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)

    def set_selected(self, selected: bool):
        self._selected = selected
        self._update_pen()

    def _update_pen(self):
        self.setPen(BOX_SELECTED_PEN if self._selected
                    else BOX_HOVER_PEN if self._hovered
                    else BOX_PEN)

    def hoverEnterEvent(self, event):  # pylint: disable=unused-argument
        self._hovered = True
        self._update_pen()

    def hoverLeaveEvent(self, event):  # pylint: disable=unused-argument
        self._hovered = False
        self._update_pen()


class HatchedRectItem(QGraphicsRectItem):
    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        paint_hatch(painter, self.rect(), self.brush().color())


class FlowPathItem(QGraphicsPathItem):
    MIN_PICK_WIDTH = 6  # thin flows are hard to hit with the mouse

    def __init__(self, key: Key, path: QPainterPath, width: float,
                 alpha: int = FLOW_ALPHA):
        super().__init__(path)
        self.key = key
        self._width = width
        self._subset_width = 0.  # width of the strand of subset instances
        self._color = QColor(FLOW_COLOR)
        self._color.setAlpha(alpha)
        self._selected = False
        self._hovered = False
        self.setAcceptHoverEvents(True)
        self._update_pen()

    def set_selected(self, selected: bool):
        self._selected = selected
        self._update_pen()

    def _update_pen(self):
        color = FLOW_SELECTED_COLOR if self._selected \
            else FLOW_HOVER_COLOR if self._hovered \
            else self._color
        width = self._width * 1.2 if self._hovered else self._width
        self.setPen(QPen(color, width))
        self.setZValue(-0.5 if self._selected or self._hovered else -1)

    def set_subset_width(self, width: float):
        self._subset_width = min(width, self._width)
        self.update()

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        if self._subset_width > 0:
            painter.setPen(QPen(SUBSET_FLOW_COLOR, self._subset_width))
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(self.path())

    def shape(self):
        stroker = QPainterPathStroker()
        stroker.setWidth(max(self.pen().widthF(), self.MIN_PICK_WIDTH))
        return stroker.createStroke(self.path())

    def boundingRect(self):
        margin = self.MIN_PICK_WIDTH / 2
        return super().boundingRect().adjusted(-margin, -margin, margin, margin)

    def hoverEnterEvent(self, event):  # pylint: disable=unused-argument
        self._hovered = True
        self._update_pen()

    def hoverLeaveEvent(self, event):  # pylint: disable=unused-argument
        self._hovered = False
        self._update_pen()


class FlowScene(GraphicsScene):
    """Columns of cluster boxes (one per k) with flows between them."""
    # Key of clicked box or flow (None for empty space) and keyboard modifiers
    item_clicked = Signal(object, object)

    LEFT_MARGIN = 20
    BOX_WIDTH = 40
    BOX_GAP = 2
    COLUMN_SPACING = 120
    COLUMN_HEIGHT = 200
    MAX_FLOW_WIDTH = 60
    LEGEND_SPACING = 15
    LEGEND_BAR_WIDTH = 160
    LEGEND_BAR_HEIGHT = 12
    LEGEND_SWATCH = 10
    LEGEND_MIN_WIDTH = 300

    def __init__(self, parent=None):
        super().__init__(parent)
        self.boxes: Dict[Key, ClusterBoxItem] = {}
        self.flows: Dict[Key, FlowPathItem] = {}
        # Orders of clusters in columns; kept so that columns don't reshuffle
        # when k_max increases, and to avoid recomputing them when only the
        # sizes change
        self.orders: Dict[int, List[int]] = {}
        self._orders_for = None  # (ks, min_flow) for which orders were computed
        self._legend_items: List[QGraphicsItem] = []
        self._plot_rect = QRectF()  # scene rect without legend
        self._plot_bottom = 0.
        self._n_instances = 0
        self._flow_tooltips: Dict[Key, str] = {}
        # Visual settings
        self.font_family = QFont().family()
        self.title = ""
        self.title_font = {"size": QFont().pointSize(), "italic": False}
        self.label_font = {"size": QFont().pointSize(), "italic": False}
        self.legend_font = {"size": QFont().pointSize(), "italic": False}
        self.flow_alpha = FLOW_ALPHA

    def _font(self, spec) -> QFont:
        font = QFont(self.font_family)
        font.setPointSize(spec["size"])
        font.setItalic(spec["italic"])
        return font

    def _add_text(self, text: str, font: QFont, x: float, y: float,
                  center_width: Optional[float] = None) -> QGraphicsTextItem:
        item = QGraphicsTextItem(text)
        item.setFont(font)
        item.setDefaultTextColor(QColor(80, 80, 80))
        if center_width is not None:
            x += (center_width - item.boundingRect().width()) / 2
        item.setPos(x, y)
        self.addItem(item)
        return item

    def reset_orders(self):
        self.orders = {}
        self._orders_for = None

    def set_clusters(self, labels: Labels, min_flow: int,
                     height_scale: float = 1, spacing_scale: float = 1,
                     silhouettes: Optional[Dict[int, float]] = None):
        """
        Draw clusterings in `labels`. If `silhouettes` is given, show the
        silhouette score of each clustering below its column label.
        """
        self.clear()
        self.boxes.clear()
        self.flows.clear()
        self._flow_tooltips.clear()
        self._legend_items = []
        self._plot_rect = QRectF()
        if not labels:
            self.reset_orders()
            return

        ks = sorted(labels)
        n = self._n_instances = len(labels[ks[0]])
        transitions = kmf.transitions(labels)
        if self._orders_for != (ks, min_flow):
            self.orders = kmf.order_clusters(ks, transitions, min_flow, self.orders)
            self._orders_for = (ks, min_flow)
        spacing = self.COLUMN_SPACING * spacing_scale
        height = self.COLUMN_HEIGHT * height_scale

        y = 5
        if self.title:
            width = (len(ks) - 1) * spacing + self.BOX_WIDTH
            title = self._add_text(self.title, self._font(self.title_font),
                                   self.LEFT_MARGIN, y, width)
            y += title.boundingRect().height()
        label_font = self._font(self.label_font)
        label_font.setBold(True)
        score_font = self._font(self.label_font)
        score_font.setPointSizeF(max(6., 0.85 * label_font.pointSizeF()))
        top = y
        for col, k in enumerate(ks):
            x = self.LEFT_MARGIN + col * spacing
            label = self._add_text(f"K={k}", label_font, x, y, self.BOX_WIDTH)
            bottom = y + label.boundingRect().height()
            if silhouettes is not None:
                score = silhouettes.get(k, np.nan)
                item = self._add_text(
                    f"{score:.2f}" if np.isfinite(score) else "–",
                    score_font, x, bottom - 2 * label.document().documentMargin(),
                    self.BOX_WIDTH)
                item.setDefaultTextColor(QColor(130, 130, 130))
                item.setToolTip(f"Silhouette score for K={k}")
                bottom = item.y() + item.boundingRect().height()
            top = max(top, bottom + 1)
        for col, k in enumerate(ks):
            x = self.LEFT_MARGIN + col * spacing
            counts = np.bincount(labels[k], minlength=k)
            heights = kmf.column_box_heights(
                counts, height, self.BOX_GAP, max(6, 90 // k))
            y = top
            for c in self.orders[k]:
                box = ClusterBoxItem(
                    (k, c), QRectF(x, y, self.BOX_WIDTH, heights[c]), counts[c])
                self.addItem(box)
                self.boxes[(k, c)] = box
                y += heights[c] + self.BOX_GAP

        flows = {
            (k, int(i), k1, int(j)): t[i, j]
            for (k, k1), t in transitions.items()
            for t in [kmf.visible_flows(t, min_flow)]
            for i, j in zip(*np.nonzero(t))}
        starts, ends = self._attachment_points(flows)
        for key, size in flows.items():
            k, i, k1, j = key
            x1, y1 = self.boxes[(k, i)].rect().right(), starts[key]
            x2, y2 = self.boxes[(k1, j)].rect().left(), ends[key]
            xm = (x1 + x2) / 2
            path = QPainterPath()
            path.moveTo(x1, y1)
            path.cubicTo(xm, y1, xm, y2, x2, y2)
            flow = FlowPathItem(key, path, max(1, size / n * self.MAX_FLOW_WIDTH),
                                self.flow_alpha)
            self._flow_tooltips[key] = \
                f"K={k} Cluster {i} → K={k1} Cluster {j} | N={size} instances"
            flow.setToolTip(self._flow_tooltips[key])
            self.addItem(flow)
            self.flows[key] = flow

        self._plot_bottom = max(box.rect().bottom() for box in self.boxes.values())
        self._plot_rect = QRectF(
            0, 0,
            2 * self.LEFT_MARGIN + (len(ks) - 1) * spacing + self.BOX_WIDTH,
            max(250, top + height))
        self.setSceneRect(self._plot_rect)

    def set_legend(self, legends: List[Legend]):
        """Show `legends` in rows below the columns; empty list removes them."""
        for item in self._legend_items:
            self.removeItem(item)
        self._legend_items = []
        rect = QRectF(self._plot_rect)
        if legends and self.boxes:
            x = self.LEFT_MARGIN
            y = self._plot_bottom + self.LEGEND_SPACING
            width = max(self.LEGEND_MIN_WIDTH, rect.width() - 2 * x)
            for legend in legends:
                if isinstance(legend, ContinuousLegend):
                    y = self._continuous_legend(legend, x, y)
                else:
                    y = self._discrete_legend(legend, x, y, width)
            rect.setBottom(max(rect.bottom(), y + 5))
            rect.setRight(max(rect.right(), max(
                item.sceneBoundingRect().right() for item in self._legend_items)
                + self.LEFT_MARGIN))
        self.setSceneRect(rect)

    def _legend_text(self, text: str, x: float, y: float) -> QGraphicsTextItem:
        item = self._add_text(text, self._font(self.legend_font), x, y)
        self._legend_items.append(item)
        return item

    def _legend_rect(self, rect: QRectF, brush: QBrush,
                     hatched: bool = False) -> QGraphicsRectItem:
        item = (HatchedRectItem if hatched else QGraphicsRectItem)(rect)
        item.setBrush(brush)
        item.setPen(BOX_PEN)
        self.addItem(item)
        self._legend_items.append(item)
        return item

    def _continuous_legend(self, legend: ContinuousLegend,
                           x: float, y: float) -> float:
        """Title, min value, gradient bar, max value in a row; return bottom"""
        title = self._legend_text(legend.title, x, y)
        x += title.boundingRect().width() + 6
        low = self._legend_text(f"{legend.vmin:.2f}", x, y)
        x += low.boundingRect().width()
        row_height = low.boundingRect().height()
        bar_width, bar_height = self.LEGEND_BAR_WIDTH, self.LEGEND_BAR_HEIGHT
        gradient = QLinearGradient(x, 0, x + bar_width, 0)
        for t, rgb in zip(np.linspace(0, 1, len(legend.colors)), legend.colors):
            gradient.setColorAt(t, QColor(*map(int, rgb[:3])))
        self._legend_rect(
            QRectF(x, y + (row_height - bar_height) / 2, bar_width, bar_height),
            QBrush(gradient))
        self._legend_text(f"{legend.vmax:.2f}", x + bar_width, y)
        return y + row_height

    def _discrete_legend(self, legend: DiscreteLegend,
                         x: float, y: float, width: float) -> float:
        """Title followed by swatches with labels, wrapped into rows that fit
        `width`; return bottom"""
        title = self._legend_text(legend.title, x, y)
        row_height = title.boundingRect().height()
        indent = x + title.boundingRect().width() + 6
        right = x + width
        swatch = self.LEGEND_SWATCH
        cx = indent
        for i, (name, color) in enumerate(legend.items):
            label = self._legend_text(name, 0, 0)
            item_width = swatch + label.boundingRect().width()
            if cx > indent and cx + item_width > right:
                cx = indent
                y += row_height
            self._legend_rect(
                QRectF(cx, y + (row_height - swatch) / 2, swatch, swatch),
                QBrush(color), i < len(legend.hatched) and legend.hatched[i])
            label.setPos(cx + swatch, y)
            cx += item_width + 8
        return y + row_height

    def _attachment_points(
        self, flows: Dict[Key, int]
    ) -> Tuple[Dict[Key, float], Dict[Key, float]]:
        """
        Vertical positions where flows leave and enter boxes. Flows of a box
        are spread over its height in proportion to their sizes and ordered
        by the position of the box at the other end, so they don't overlap.
        """
        def center(k, c):
            return self.boxes[(k, c)].rect().center().y()

        outgoing, incoming = {}, {}
        for key, size in flows.items():
            k, i, k1, j = key
            outgoing.setdefault((k, i), []).append((center(k1, j), size, key))
            incoming.setdefault((k1, j), []).append((center(k, i), size, key))

        def spread(attached):
            points = {}
            for box_key, items in attached.items():
                rect = self.boxes[box_key].rect()
                total = sum(size for _, size, _ in items)
                y = rect.top()
                for _, size, key in sorted(items):
                    h = rect.height() * size / total
                    points[key] = y + h / 2
                    y += h
            return points

        return spread(outgoing), spread(incoming)

    def set_box_styles(self, colors: Dict[Key, QColor], tooltips: Dict[Key, str]):
        for key, box in self.boxes.items():
            box.set_fill_color(colors[key])
            box.setToolTip(tooltips[key])

    def set_subset(self, counts: Optional[Dict[Key, int]]):
        """
        Show numbers of subset instances in boxes and flows: as the filled
        part of each box and as a strand within each flow; None removes them.
        """
        for key, box in self.boxes.items():
            box.set_subset_fraction(
                None if counts is None or not box.size
                else counts.get(key, 0) / box.size)
        for key, flow in self.flows.items():
            count = 0 if counts is None else counts.get(key, 0)
            flow.set_subset_width(
                max(1, count / self._n_instances * self.MAX_FLOW_WIDTH)
                if count else 0)
            tooltip = self._flow_tooltips[key]
            if counts is not None:
                tooltip += f" | Subset: {count}"
            flow.setToolTip(tooltip)

    def set_selection(self, selection: Set[Key]):
        for items in (self.boxes, self.flows):
            for key, item in items.items():
                item.set_selected(key in selection)

    def item_at(self, pos: QPointF) -> Optional[Key]:
        """Key of the box or flow at `pos`; of overlapping flows, the one
        whose center line is closest to `pos`."""
        items = self.items(pos)
        for item in items:
            if isinstance(item, ClusterBoxItem):
                return item.key
        flows = [item for item in items if isinstance(item, FlowPathItem)]
        if not flows:
            return None

        def distance(flow):
            path = flow.path()
            return min(QLineF(pos, path.pointAtPercent(t / 100)).length()
                       for t in range(101))

        return min(flows, key=distance).key

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.item_clicked.emit(self.item_at(event.scenePos()),
                                   event.modifiers())
        event.accept()


class FlowView(QGraphicsView):
    """Graphics view that zooms with Ctrl + mouse wheel."""
    def wheelEvent(self, event):
        if event.modifiers() & Qt.ControlModifier:
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.scale(factor, factor)
            event.accept()
        else:
            super().wheelEvent(event)


def run_clustering(
    data: Table, preprocessed: Optional[Table], known: Labels,
    ks: List[int], state: TaskState
) -> Tuple[Table, Labels, Dict[int, float], Dict[int, np.ndarray]]:
    """Cluster for `ks`, reusing `known`; return preprocessed data,
    clusterings, and silhouette scores of new clusterings and their clusters."""
    if preprocessed is None:
        preprocessed = kmf.preprocess(data)
    labels = kmf.cluster(preprocessed, ks, known, state)
    new = {k: lab for k, lab in labels.items() if k not in known}
    return (preprocessed, labels, *kmf.silhouettes(preprocessed, new))


def features_checksum(data: Table) -> int:
    """Checksum of features, that is, of everything that affects clustering"""
    x = data.X
    if sp.issparse(x):
        x = x.tocsr()
        arrays = (x.data, x.indices, x.indptr)
    else:
        arrays = (x, )
    checksum = zlib.adler32(repr(x.shape).encode())
    for array in arrays:
        checksum = zlib.adler32(np.ascontiguousarray(array), checksum)
    return checksum


class FlowContextHandler(PerfectDomainContextHandler):
    """
    Context handler for widgets in which all settings depend on data.

    Contexts match only if domains are the same. `DomainContextHandler` would
    also reuse contexts of other domains, in particular those that don't
    refer to any variables, instead of using defaults for unseen data.

    Contexts are saved as dictionaries, not as (pickled) instances of
    `Context`, so that workflows can be saved as plain literals.
    """
    DOMAIN_PARTS = ("attributes", "class_vars", "metas")

    def initialize(self, instance, data=None):
        if isinstance(data, dict) and "context_settings" in data:
            data = {**data,
                    "context_settings": [
                        self._context_from_dict(context)
                        if isinstance(context, dict) else context
                        for context in data["context_settings"]]}
        super().initialize(instance, data)

    def pack_data(self, widget):
        data = super().pack_data(widget)
        data["context_settings"] = [
            self._context_to_dict(context) for context in data["context_settings"]]
        return data

    @classmethod
    def _context_to_dict(cls, context: Context) -> Dict[str, Any]:
        # When saving literals, canvas considers any container that appears
        # more than once as recursive, so containers must not be shared. An
        # empty tuple is always the same object, hence lists for domain parts.
        def unshared(obj):
            if isinstance(obj, dict):
                return {unshared(key): unshared(val) for key, val in obj.items()}
            if isinstance(obj, (list, tuple)):
                return type(obj)([unshared(val) for val in obj])
            return obj

        return {name: unshared(list(value) if name in cls.DOMAIN_PARTS else value)
                for name, value in vars(context).items()}

    @classmethod
    def _context_from_dict(cls, data: Dict[str, Any]) -> Context:
        return Context(**{
            name: tuple(value) if name in cls.DOMAIN_PARTS else copy.deepcopy(value)
            for name, value in data.items()})

    def reset_context_settings(self, widget):
        """Set context settings to their defaults. Call when no context is open"""
        for setting, _, instance in \
                self.provider.traverse_settings(instance=widget):
            if isinstance(setting, ContextSetting):
                setattr(instance, setting.name, copy.deepcopy(setting.default))


class OWKMeansFlow(OWWidget, ConcurrentWidgetMixin):
    name = "k-Means Flow"
    description = "Visualize k-means clustering across multiple k values " \
                  "as an interactive flow diagram."
    icon = "icons/KMeansFlow-symbolic.svg"
    replaces = ["orangecontrib.prototypes.widgets.owkmeansflow.OWKMeansFlow"]
    priority = 2105
    keywords = "kmeans, clustering, flow, sankey"
    graph_name = "scene"

    class Inputs:
        data = Input("Data", Table, default=True)
        data_subset = Input("Data Subset", Table)

    class Outputs:
        selected_data = Output("Selected Data", Table, default=True)
        annotated_data = Output(ANNOTATED_DATA_SIGNAL_NAME, Table)

    class Error(OWWidget.Error):
        clustering_failed = Msg("Clustering failed: {}")
        invalid_k_range = Msg("K min must be less than K max")
        no_attributes = Msg("Data is missing features.")

    class Warning(OWWidget.Warning):
        no_sparse_normalization = Msg("Sparse data cannot be normalized")
        subset_not_subset = Msg(
            "Subset data contains some instances that do not appear in input data")
        subset_independent = Msg("No subset data instances appear in input data")

    settingsHandler = FlowContextHandler()
    settings_version = 2

    # All settings depend on data: for data with a known domain, the widget
    # restores the settings last used with it, otherwise it uses defaults
    k_min = ContextSetting(2)
    k_max = ContextSetting(8)
    min_flow_size = ContextSetting(10)
    bar_height_percent = ContextSetting(100)
    spacing_percent = ContextSetting(100)
    # Stored by name because SILHOUETTE is not a variable from the domain
    color_feature_name: str = ContextSetting("")
    color_by_silhouette: bool = ContextSetting(False)
    order_color_by_relevance = ContextSetting(False)
    show_silhouette = ContextSetting(False)
    show_legend = ContextSetting(True)
    visual_settings = ContextSetting({}, schema_only=True)
    # Selected boxes and flows (see Key), saved with the workflow
    selection: List[Tuple[int, ...]] = ContextSetting([], schema_only=True)
    # Indices of clusters are meaningful only for the same data, not for any
    # data with the same domain
    selection_checksum: Optional[int] = ContextSetting(None, schema_only=True)

    # Settings from workflows saved before settings depended on data; they are
    # used for the first data the widget receives
    legacy_settings: Dict[str, Any] = Setting({}, schema_only=True)

    def __init__(self):
        OWWidget.__init__(self)
        ConcurrentWidgetMixin.__init__(self)
        self.data: Optional[Table] = None
        self.preprocessed: Optional[Table] = None
        self.clusterings: Labels = {}  # all clusterings of current data
        self.labels: Labels = {}  # clusterings for current k range
        self.silhouettes: Dict[int, float] = {}  # scores of all clusterings
        self.cluster_silhouettes: Dict[int, np.ndarray] = {}  # ... and clusters
        self.selected: Set[Key] = set()
        # Restored selection, applied when clustering is done
        self._pending_selection: Optional[Set[Key]] = None
        self.color_feature: Optional[Variable] = None
        self.subset_data: Optional[Table] = None
        # Which instances of data are in subset; None if no (matching) subset
        self.subset_mask: Optional[np.ndarray] = None

        box = gui.vBox(self.controlArea, "Number of clusters")
        gui.spin(box, self, "k_min", minv=2, maxv=19, label="From:",
                 callback=self._on_k_min_changed)
        gui.spin(box, self, "k_max", minv=3, maxv=20, label="To:",
                 callback=self._on_k_max_changed)

        box = gui.vBox(self.controlArea, "Color")
        self.color_vars = VariableListModel(placeholder="(no feature)")
        self.color_list = ListViewFilter(model=self.color_vars)
        self.color_list.setSelectionMode(ListViewFilter.SingleSelection)
        self.color_list.setItemDelegate(SeparatedListDelegate(self.color_list))
        self.color_list.selectionModel().selectionChanged.connect(
            self._on_color_var_selected)
        self.color_list.setMinimumSize(QSize(30, 100))
        self.color_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        box.layout().addWidget(self.color_list)
        gui.checkBox(box, self, "order_color_by_relevance",
                     "Order by relevance to clusters",
                     callback=self._order_color_vars)

        box = gui.vBox(self.controlArea, "Visuals")
        gui.spin(box, self, "min_flow_size", minv=1, maxv=1000,
                 label="Min flow size:", callback=self._on_visuals_changed)
        gui.hSlider(box, self, "bar_height_percent", label="Bar height",
                    minValue=50, maxValue=250, step=5,
                    callback=self._on_visuals_changed)
        gui.hSlider(box, self, "spacing_percent", label="Spacing",
                    minValue=50, maxValue=150, step=5,
                    callback=self._on_visuals_changed)
        gui.checkBox(box, self, "show_silhouette", "Show silhouette scores",
                     callback=self._update_scene)
        gui.checkBox(box, self, "show_legend", "Show legend",
                     callback=self._update_colors)
        gui.rubber(self.controlArea)

        self.scene = FlowScene(self)
        self.scene.item_clicked.connect(self._on_item_clicked)
        self.view = FlowView(self.scene)
        self.view.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.view.setRenderHint(QPainter.Antialiasing)
        self.view.setMinimumSize(400, 300)
        self.mainArea.layout().addWidget(self.view)

        self.color_map = DEFAULT_COLOR_MAP
        self.palette = PALETTE_FROM_DATA
        initial = self._initial_visual_settings()
        self._visual_defaults: Dict[KeyType, ValueType] = {
            (box, label, param): default
            for box, labels in initial.items()
            for label, params in labels.items()
            for param, (_, default) in params.items()}
        self._visual_settings_dlg = VisualSettingsDialog(self, initial)

    @Inputs.data
    def set_data(self, data: Optional[Table]):
        self.cancel()
        self.closeContext()
        self.data = data
        self.preprocessed = None
        self.clusterings = {}
        self.silhouettes = {}
        self.cluster_silhouettes = {}
        self.labels = {}
        self._set_selected(set())
        self._restore_settings()
        self.scene.reset_orders()
        self._order_color_vars()
        if self.color_by_silhouette and SILHOUETTE in self.color_vars:
            self.color_feature = SILHOUETTE
        else:
            self.color_feature = next(
                (var for var in self.color_vars
                 if isinstance(var, Variable) and var is not SILHOUETTE
                 and var.name == self.color_feature_name),
                None)
        self._select_color_var()
        self._update_subset_mask()
        self._start_clustering()

    def _restore_settings(self):
        """Use settings last used with such data, or defaults for new data"""
        self.settingsHandler.reset_context_settings(self)
        self._pending_selection = None
        if self.data is not None:
            checksum = features_checksum(self.data)
            self.openContext(self.data)
            if self.legacy_settings:
                for name, value in self.legacy_settings.items():
                    setattr(self, name, value)
                self.selection_checksum = checksum
                self.legacy_settings = {}
            if self.selection_checksum != checksum:
                self.selection = []
                self.selection_checksum = checksum
            self._pending_selection = \
                {tuple(key) for key in self.selection} or None
        self._restore_visual_settings()

    @Inputs.data_subset
    def set_subset_data(self, subset: Optional[Table]):
        self.subset_data = subset
        self._update_subset_mask()
        self._update_colors()

    def _update_subset_mask(self):
        self.Warning.subset_independent.clear()
        self.Warning.subset_not_subset.clear()
        self.subset_mask = None
        if self.data is None or self.subset_data is None:
            return
        mask = np.isin(self.data.ids, self.subset_data.ids)
        if not mask.any():
            if len(self.subset_data):
                self.Warning.subset_independent()
            return
        self.subset_mask = mask
        if np.isin(self.subset_data.ids, self.data.ids, invert=True).any():
            self.Warning.subset_not_subset()

    # Clustering

    def _on_k_min_changed(self):
        self.k_max = max(self.k_max, self.k_min + 1)
        self._start_clustering()

    def _on_k_max_changed(self):
        self.k_min = min(self.k_min, self.k_max - 1)
        self._start_clustering()

    def _start_clustering(self):
        self.cancel()
        self.Error.clear()
        self.Warning.no_sparse_normalization.clear()
        if self.data is None:
            self._set_labels({})
        elif not self.data.domain.attributes:
            self.Error.no_attributes()
            self._set_labels({})
        elif self.k_min >= self.k_max:
            self.Error.invalid_k_range()
            self._set_labels({})
        else:
            if sp.issparse(self.data.X):
                self.Warning.no_sparse_normalization()
            ks = list(range(self.k_min, self.k_max + 1))
            if all(k in self.clusterings for k in ks):
                self._set_labels({k: self.clusterings[k] for k in ks})
            else:
                self.start(run_clustering, self.data, self.preprocessed,
                           dict(self.clusterings), ks)

    def on_done(self, result):
        self.preprocessed, labels, silhouettes, cluster_silhouettes = result
        self.clusterings.update(labels)
        self.silhouettes.update(silhouettes)
        self.cluster_silhouettes.update(cluster_silhouettes)
        self._set_labels(labels)

    def on_exception(self, ex: Exception):
        self.Error.clustering_failed(str(ex))
        self._set_labels({})

    def on_partial_result(self, _):
        pass

    def _set_labels(self, labels: Labels):
        self.labels = labels
        if self._pending_selection is not None and labels:
            self.selected, self._pending_selection = self._pending_selection, None
        if self.order_color_by_relevance:
            self._order_color_vars()
        self._update_scene()
        self.commit()

    # Display

    def _on_visuals_changed(self):
        if self._update_scene():
            self.commit()

    def _update_scene(self) -> bool:
        """Redraw; return True if selection changed because selected items
        (e.g. flows below min flow size) are no longer shown."""
        self.scene.set_clusters(
            self.labels, self.min_flow_size,
            self.bar_height_percent / 100, self.spacing_percent / 100,
            self.silhouettes if self.show_silhouette else None)
        shown = self.selected & (self.scene.boxes.keys() | self.scene.flows.keys())
        changed = shown != self.selected
        if changed:
            self._set_selected(shown)
        self.scene.set_selection(self.selected)
        self._update_colors()
        return changed

    def _update_colors(self):
        # pylint: disable=too-many-branches
        if not self.labels:
            return
        var = self.color_feature
        legend: Optional[Legend] = None
        subset = self._subset_counts()
        tooltips = {
            (k, c): f"K={k} | Cluster {c} | N={count}"
            for k, lab in self.labels.items()
            for c, count in enumerate(np.bincount(lab, minlength=k))}
        if var is None:
            colors = dict.fromkeys(tooltips, NO_COLOR)
        elif var is SILHOUETTE:
            colors = {}
            scores = {k: self.cluster_silhouettes[k] for k in self.labels}
            # Common scale for all columns, as for features
            normalized, vmin, vmax = kmf.normalize_means(scores)
            legend = self._continuous_legend("Silhouette", vmin, vmax)
            for k, norm in normalized.items():
                rgb = COLOR_MAPS[self.color_map](norm)
                scores = self.cluster_silhouettes[k]
                for c in range(k):
                    if np.isfinite(scores[c]):
                        colors[(k, c)] = QColor(*map(int, rgb[c, :3]))
                        tooltips[(k, c)] += f"\nSilhouette: {scores[c]:.2f}"
                    else:
                        colors[(k, c)] = NO_COLOR
        elif var.is_continuous:
            column = self.data.get_column(var).astype(float)
            means = kmf.cluster_means(column, self.labels)
            normalized, vmin, vmax = kmf.normalize_means(means)
            legend = self._continuous_legend(f"Mean {var.name}", vmin, vmax)
            colors = {}
            for k, norm in normalized.items():
                rgb = COLOR_MAPS[self.color_map](norm)
                for c in range(k):
                    colors[(k, c)] = QColor(*map(int, rgb[c, :3]))
                    if np.isfinite(means[k][c]):
                        tooltips[(k, c)] += f"\nMean {var.name}: {means[k][c]:.2f}"
        else:
            column = self.data.get_column(var).astype(float)
            dists = kmf.cluster_distributions(column, len(var.values), self.labels)
            qcolors = self._value_colors(var)
            palette = np.array([[c.red(), c.green(), c.blue()] for c in qcolors])
            legend = DiscreteLegend(var.name, list(zip(var.values, qcolors)))
            colors = {}
            for k, dist in dists.items():
                rgb = np.round(dist @ palette).astype(int)
                for c in range(k):
                    colors[(k, c)] = QColor(*rgb[c])
                    top = sorted(((p, name) for p, name in zip(dist[c], var.values)
                                  if p > 0), key=lambda x: (-x[0], x[1]))[:3]
                    if top:
                        tooltips[(k, c)] += f"\nDistribution of {var.name}:" + "".join(
                            f"\n{round(p * 100)}% {name}" for p, name in top)
        legends = [legend] if legend is not None else []
        if subset is not None:
            for key, box in self.scene.boxes.items():
                if box.size:
                    count = subset.get(key, 0)
                    tooltips[key] += f"\nSubset: {count} of {box.size} " \
                                     f"({round(100 * count / box.size)}%)"
            legends.append(DiscreteLegend(
                "Data subset", [("included", NO_COLOR), ("not included", NO_COLOR)],
                (True, False)))
        self.scene.set_box_styles(colors, tooltips)
        self.scene.set_subset(subset)
        self.scene.set_legend(legends if self.show_legend else [])

    def _value_colors(self, var: DiscreteVariable) -> List[QColor]:
        """Colors of values of `var`, followed by the color of missing values"""
        colors = list(var.palette.qcolors_w_nan)
        if self.palette != PALETTE_FROM_DATA:
            rgb = PALETTES[self.palette].palette
            n_values = len(var.values)
            if n_values > len(rgb):
                rgb = np.resize(np.vstack((rgb, Glasbey.palette)), (n_values, 3))
            colors[:-1] = [QColor(*map(int, color)) for color in rgb[:n_values]]
        return colors

    def _subset_counts(self) -> Optional[Dict[Key, int]]:
        """Numbers of subset instances in clusters and flows, or None"""
        if self.subset_mask is None or not self.labels:
            return None
        mask = self.subset_mask
        counts = {}
        for k, lab in self.labels.items():
            for c, count in enumerate(np.bincount(lab[mask], minlength=k)):
                counts[(k, c)] = int(count)
        transitions = kmf.transitions(
            {k: lab[mask] for k, lab in self.labels.items()})
        for (k, k1), t in transitions.items():
            for i, j in zip(*np.nonzero(t)):
                counts[(k, int(i), k1, int(j))] = int(t[i, j])
        return counts

    def _continuous_legend(self, title: str, vmin: float, vmax: float
                           ) -> ContinuousLegend:
        return ContinuousLegend(
            title, vmin, vmax, COLOR_MAPS[self.color_map](np.linspace(0, 1, 21)))

    # Color variable list

    def _order_color_vars(self):
        # Groups of variables as in other Orange widgets: class variables,
        # features, metas; with ordering by relevance, each group is ordered
        groups = []
        if self.data is not None:
            domain = self.data.domain
            for part in (domain.class_vars, domain.attributes, domain.metas):
                variables = [var for var in part if var.is_primitive()]
                if self.order_color_by_relevance and self.labels and variables:
                    scores = kmf.feature_relevance(
                        self.data, variables, self.labels[max(self.labels)])
                    variables = [variables[i]
                                 for i in np.argsort(-scores, kind="stable")]
                if variables:
                    groups.append(variables)
        items = [None]
        if self.data is not None and self.data.domain.attributes:
            items.append(SILHOUETTE)  # data can be clustered
        for variables in groups:
            items += [LabelledSeparator()] + variables
        with signal_blocking(self.color_list.selectionModel()):
            self.color_vars[:] = items
        self._select_color_var()

    def _select_color_var(self):
        selection_model = self.color_list.selectionModel()
        with signal_blocking(selection_model):
            if self.color_feature in self.color_vars:
                row = self.color_vars.indexOf(self.color_feature)
                self.color_list.setCurrentIndex(self.color_list.model().mapFromSource(
                    self.color_vars.index(row)))
            else:
                selection_model.clearSelection()

    def _on_color_var_selected(self):
        rows = self.color_list.selectionModel().selectedRows()
        self.color_feature = rows[0].data(gui.TableVariable) if rows else None
        self.color_by_silhouette = self.color_feature is SILHOUETTE
        self.color_feature_name = self.color_feature.name \
            if isinstance(self.color_feature, Variable) \
            and not self.color_by_silhouette else ""
        self._update_colors()

    # Selection and output

    def _on_item_clicked(self, key: Optional[Key], modifiers=Qt.NoModifier):
        # Plain click selects a single item (or clears on empty space);
        # Shift adds to selection; Ctrl (Cmd on macOS) toggles
        if modifiers & Qt.ControlModifier:
            if key is not None:
                self._set_selected(self.selected ^ {key})
        elif modifiers & Qt.ShiftModifier:
            if key is not None:
                self._set_selected(self.selected | {key})
        else:
            self._set_selected({key} if key is not None else set())
        self.scene.set_selection(self.selected)
        self.commit()

    def _set_selected(self, selected: Set[Key]):
        self.selected = selected
        self.selection = sorted(tuple(map(int, key)) for key in selected)

    def commit(self):
        if self.data is None:
            self.Outputs.selected_data.send(None)
            self.Outputs.annotated_data.send(None)
            return
        mask = np.zeros(len(self.data), dtype=bool)
        for key in self.selected:
            if len(key) == 2:  # box
                k, c = key
                mask |= self.labels[k] == c
            else:  # flow
                k, i, k1, j = key
                mask |= (self.labels[k] == i) & (self.labels[k1] == j)
        indices = np.flatnonzero(mask)
        self.Outputs.selected_data.send(
            self.data[indices] if len(indices) else None)
        self.Outputs.annotated_data.send(create_annotated_table(self.data, indices))

    def onDeleteWidget(self):
        self.shutdown()
        super().onDeleteWidget()

    # Visual settings

    FONTS_BOX, ANNOT_BOX, COLORS_BOX = "Fonts", "Annotations", "Colors"
    TITLE_LABEL, LABELS_LABEL, LEGEND_LABEL = "Title", "Column labels", "Legend"
    COLOR_MAP_LABEL, PALETTE_LABEL, FLOWS_LABEL = \
        "Numeric color map", "Categorical palette", "Flow opacity"
    # Keys that were renamed, but may still appear in saved workflows
    RENAMED_VISUAL_SETTINGS = {
        (COLORS_BOX, "Color map", "Color map"):
            (COLORS_BOX, COLOR_MAP_LABEL, COLOR_MAP_LABEL)}

    def _initial_visual_settings(self):
        def font():
            return {Updater.SIZE_LABEL: (range(4, 50), QFont().pointSize()),
                    Updater.IS_ITALIC_LABEL: (None, False)}

        return {
            self.FONTS_BOX: {
                Updater.FONT_FAMILY_LABEL: {
                    Updater.FONT_FAMILY_LABEL:
                        (available_font_families(), default_font_family())},
                self.TITLE_LABEL: font(),
                self.LABELS_LABEL: font(),
                self.LEGEND_LABEL: font(),
            },
            self.ANNOT_BOX: {
                self.TITLE_LABEL: {self.TITLE_LABEL: ("", "")},
            },
            self.COLORS_BOX: {
                self.COLOR_MAP_LABEL: {
                    self.COLOR_MAP_LABEL: (list(COLOR_MAPS), DEFAULT_COLOR_MAP)},
                self.PALETTE_LABEL: {
                    self.PALETTE_LABEL:
                        ([PALETTE_FROM_DATA, *PALETTES], PALETTE_FROM_DATA)},
                self.FLOWS_LABEL: {
                    Updater.ALPHA_LABEL: (range(0, 256, 5), FLOW_ALPHA)},
            },
        }

    def set_visual_settings(self, key: KeyType, value: ValueType):
        self._apply_visual_setting(key, value)
        # pylint: disable=unsupported-assignment-operation
        self.visual_settings[key] = value
        self._update_scene()

    def _restore_visual_settings(self):
        """Apply `visual_settings`, and defaults for those not included, to the
        scene and to the dialog"""
        # changes in the dialog call set_visual_settings, which would also
        # store the defaults
        stored = {self.RENAMED_VISUAL_SETTINGS.get(key, key): value
                  for key, value in self.visual_settings.items()}
        for key, default in self._visual_defaults.items():
            value = stored.get(key, default)
            try:
                self._visual_settings_dlg.apply_settings([(key, value)])
            except ValueError:  # e.g. a font that is not available here
                value = default
                self._visual_settings_dlg.apply_settings([(key, value)])
            self._apply_visual_setting(key, value)
        self.visual_settings = stored

    def _apply_visual_setting(self, key: KeyType, value: ValueType):
        box, label, param = key
        scene = self.scene
        if box == self.FONTS_BOX:
            if label == Updater.FONT_FAMILY_LABEL:
                scene.font_family = value
            else:
                font = {self.TITLE_LABEL: scene.title_font,
                        self.LEGEND_LABEL: scene.legend_font}.get(
                            label, scene.label_font)
                font["size" if param == Updater.SIZE_LABEL else "italic"] = value
        elif box == self.ANNOT_BOX:
            scene.title = value
        elif label == self.COLOR_MAP_LABEL:
            if value in COLOR_MAPS:
                self.color_map = value
        elif label == self.PALETTE_LABEL:
            if value == PALETTE_FROM_DATA or value in PALETTES:
                self.palette = value
        elif label == self.FLOWS_LABEL:
            scene.flow_alpha = value

    @classmethod
    def migrate_settings(cls, settings: Dict[str, Any], version: Optional[int]):
        if not version or version < 2:
            # These became context settings, but the data is not known yet
            legacy = {
                name: settings.pop(name)
                for name in (
                    "k_min", "k_max", "min_flow_size", "bar_height_percent",
                    "spacing_percent", "color_feature_name",
                    "color_by_silhouette", "order_color_by_relevance",
                    "show_silhouette", "show_legend", "visual_settings",
                    "selection")
                if name in settings}
            if legacy:
                settings["legacy_settings"] = legacy

    def send_report(self):
        self.report_items((
            ("K range", f"{self.k_min} – {self.k_max}"),
            ("Min flow size", str(self.min_flow_size)),
            ("Color", self.color_feature.name if self.color_feature else "–"),
            ("Data subset", f"{int(self.subset_mask.sum())} instances"
             if self.subset_mask is not None else "–"),
        ))
        if self.labels:
            self.report_plot()
        if self.data is not None:
            self.report_data("Data", self.data)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWKMeansFlow).run(Table("heart_disease"))
