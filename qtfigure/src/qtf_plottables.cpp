/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "qtf_plottables.h"
#include "qtf_items.h"

#include <algorithm>
#include <cmath>

namespace qtfigure {

//------------------------------------------------------------------------------------------------------------
void colour_map_plottable::draw(QCPPainter *painter)
{
	if (mMapData->isEmpty() || !mKeyAxis || !mValueAxis) return;
	if (painter->modes().testFlag(QCPPainter::pmVectorized) || Qt::Horizontal != keyAxis()->orientation())
	{
		QCPColorMap::draw(painter);
		m_dirty = false;
		return;
	}
	if (m_dirty || mMapImageInvalidated)
	{
		updateMapImage();
		m_dirty = false;
	}
	applyDefaultAntialiasingHint(painter);
	// cells are centred on the range ends: the image extends half a cell beyond them
	const QCPRange kr = mMapData->keyRange(), vr = mMapData->valueRange();
	const int ks = mMapData->keySize(), vs = mMapData->valueSize();
	const double hk = ks > 1 ? 0.5 * kr.size() / (ks - 1) : 0.5;
	const double hv = vs > 1 ? 0.5 * vr.size() / (vs - 1) : 0.5;
	// first line of mMapImage = highest value (QCPColorMap::updateMapImage)
	const QPointF p0 = coordsToPixels(kr.lower - hk, vr.upper + hv);
	const QPointF p1 = coordsToPixels(kr.upper + hk, vr.lower - hv);
	painter->save();
	painter->setRenderHint(QPainter::SmoothPixmapTransform, mInterpolate);
	if (mTightBoundary)
		painter->setClipRect(QRectF(coordsToPixels(kr.lower, vr.lower), coordsToPixels(kr.upper, vr.upper)).normalized(), Qt::IntersectClip);
	painter->translate(p0);
	painter->scale(p1.x() >= p0.x() ? 1.0 : -1.0, p1.y() >= p0.y() ? 1.0 : -1.0);
	painter->drawImage(QRectF(0, 0, std::fabs(p1.x() - p0.x()), std::fabs(p1.y() - p0.y())), mMapImage);
	painter->restore();
}

//------------------------------------------------------------------------------------------------------------
bar_plottable::bar_plottable(QCPAxis *key_axis, QCPAxis *value_axis)
	: QCPAbstractPlottable(key_axis, value_axis), m_bar_type(BAR_SOLID)
{
	setPen(QPen(Qt::black));
	setBrush(QBrush(Qt::gray));
}

void bar_plottable::set_data(const std::vector<double> &x, const std::vector<double> &y)
{
	size_t n = std::min(x.size(), y.size());
	m_x.assign(x.begin(), x.begin() + n);
	m_y.assign(y.begin(), y.begin() + n);
}

void bar_plottable::bar_edges(size_t k, double &left, double &right) const
{
	const size_t n = m_x.size();
	if (1 == n) { left = m_x[0] - 0.5; right = m_x[0] + 0.5; return; }
	if (0 == k) left = m_x[0] - 0.5 * (m_x[1] - m_x[0]);
	else        left = 0.5 * (m_x[k - 1] + m_x[k]);
	if (n - 1 == k) right = m_x[k] + 0.5 * (m_x[k] - m_x[k - 1]);
	else            right = 0.5 * (m_x[k] + m_x[k + 1]);
}

double bar_plottable::selectTest(const QPointF &, bool, QVariant *) const
{
	return -1;
}

QCPRange bar_plottable::getKeyRange(bool &foundRange, QCP::SignDomain inSignDomain) const
{
	foundRange = false;
	QCPRange r;
	for (size_t k = 0; k < m_x.size(); ++k)
	{
		double l, rr;
		bar_edges(k, l, rr);
		for (double v : { l, rr })
		{
			if (!std::isfinite(v)) continue;
			if (QCP::sdPositive == inSignDomain && v <= 0) continue;
			if (QCP::sdNegative == inSignDomain && v >= 0) continue;
			if (!foundRange) { r = QCPRange(v, v); foundRange = true; }
			else r.expand(v);
		}
	}
	return r;
}

QCPRange bar_plottable::getValueRange(bool &foundRange, QCP::SignDomain inSignDomain, const QCPRange &) const
{
	foundRange = false;
	QCPRange r;
	for (double v : m_y)
	{
		if (!std::isfinite(v)) continue;
		if (QCP::sdPositive == inSignDomain && v <= 0) continue;
		if (QCP::sdNegative == inSignDomain && v >= 0) continue;
		if (!foundRange) { r = QCPRange(v, v); foundRange = true; }
		else r.expand(v);
	}
	if (foundRange && QCP::sdPositive != inSignDomain) r.expand(0.0); // bars start at 0
	return r;
}

void bar_plottable::draw(QCPPainter *painter)
{
	if (m_x.empty() || BAR_NONE == m_bar_type) return;
	QCPAxis *ka = keyAxis(), *va = valueAxis();
	if (!ka || !va) return;
	const double base = (QCPAxis::stLogarithmic == va->scaleType()) ? va->range().lower : 0.0;
	const QCPRange kr = ka->range();
	QColor fill = brush().color();
	QPen outline = pen();
	painter->setRenderHint(QPainter::Antialiasing, false);

	// solid parts: one step polygon per run of finite values (fast with many bars, e.g. a 65536-bin histogram)
	if (BAR_SOLID == m_bar_type || BAR_SOLIDEDGE == m_bar_type)
	{
		painter->setPen(Qt::NoPen);
		painter->setBrush(QBrush(fill));
		QPolygonF poly;
		auto flush = [&]() {
			if (poly.size() > 2) painter->drawPolygon(poly);
			poly.clear();
		};
		double last_right = 0.0;
		for (size_t k = 0; k < m_x.size(); ++k)
		{
			double l, r;
			bar_edges(k, l, r);
			if (r < kr.lower || l > kr.upper || !std::isfinite(m_y[k])) { if (!poly.isEmpty()) { poly << coordsToPixels(last_right, base); flush(); } continue; }
			if (poly.isEmpty()) poly << coordsToPixels(l, base);
			poly << coordsToPixels(l, m_y[k]) << coordsToPixels(r, m_y[k]);
			last_right = r;
		}
		if (!poly.isEmpty()) { poly << coordsToPixels(last_right, base); flush(); }
	}
	if (BAR_EDGE == m_bar_type || BAR_SOLIDEDGE == m_bar_type)
	{
		QPen p = outline;
		if (BAR_EDGE == m_bar_type) p.setColor(fill);
		else p.setColor(Qt::black);
		p.setWidthF(BAR_EDGE == m_bar_type ? 2.0 : 1.0);
		painter->setPen(p);
		painter->setBrush(Qt::NoBrush);
		for (size_t k = 0; k < m_x.size(); ++k)
		{
			double l, r;
			bar_edges(k, l, r);
			if (r < kr.lower || l > kr.upper || !std::isfinite(m_y[k])) continue;
			painter->drawRect(QRectF(coordsToPixels(l, m_y[k]), coordsToPixels(r, base)).normalized());
		}
	}
	if (BAR_TOPLINE == m_bar_type)
	{
		QPen p(fill);
		p.setWidthF(2.0);
		painter->setPen(p);
		for (size_t k = 0; k < m_x.size(); ++k)
		{
			double l, r;
			bar_edges(k, l, r);
			if (r < kr.lower || l > kr.upper || !std::isfinite(m_y[k])) continue;
			painter->drawLine(QLineF(coordsToPixels(l, m_y[k]), coordsToPixels(r, m_y[k])));
		}
	}
}

void bar_plottable::drawLegendIcon(QCPPainter *painter, const QRectF &rect) const
{
	QRectF r = rect.adjusted(2, 2, -2, -2);
	QColor fill = brush().color();
	switch (m_bar_type)
	{
	case BAR_SOLID: painter->fillRect(r, fill); break;
	case BAR_EDGE: painter->setPen(QPen(fill, 2)); painter->setBrush(Qt::NoBrush); painter->drawRect(r); break;
	case BAR_SOLIDEDGE: painter->fillRect(r, fill); painter->setPen(QPen(Qt::black)); painter->setBrush(Qt::NoBrush); painter->drawRect(r); break;
	case BAR_TOPLINE: painter->setPen(QPen(fill, 2)); painter->drawLine(r.topLeft(), r.topRight()); break;
	default: break;
	}
}

//------------------------------------------------------------------------------------------------------------
rgb_image_plottable::rgb_image_plottable(QCPAxis *key_axis, QCPAxis *value_axis)
	: QCPAbstractPlottable(key_axis, value_axis), m_sx(1.0), m_sy(1.0)
{
}

void rgb_image_plottable::set_image(const QImage &image, double sx, double sy)
{
	m_image = image;
	m_sx = sx;
	m_sy = sy;
}

double rgb_image_plottable::selectTest(const QPointF &, bool, QVariant *) const
{
	return -1;
}

QCPRange rgb_image_plottable::getKeyRange(bool &foundRange, QCP::SignDomain) const
{
	foundRange = !m_image.isNull();
	return QCPRange(-0.5 * m_sx, (m_image.width() - 0.5) * m_sx);
}

QCPRange rgb_image_plottable::getValueRange(bool &foundRange, QCP::SignDomain, const QCPRange &) const
{
	foundRange = !m_image.isNull();
	return QCPRange(-0.5 * m_sy, (m_image.height() - 0.5) * m_sy);
}

void rgb_image_plottable::draw(QCPPainter *painter)
{
	if (m_image.isNull()) return;
	QCPAxis *ka = keyAxis(), *va = valueAxis();
	if (!ka || !va) return;
	const int w = m_image.width(), h = m_image.height();
	QCPRange kr = ka->range(), vr = va->range();
	int i0 = std::max(0, (int)std::floor(kr.lower / m_sx + 0.5));
	int i1 = std::min(w - 1, (int)std::floor(kr.upper / m_sx + 0.5));
	int j0 = std::max(0, (int)std::floor(vr.lower / m_sy + 0.5));
	int j1 = std::min(h - 1, (int)std::floor(vr.upper / m_sy + 0.5));
	if (i0 > i1 || j0 > j1) return;
	QPointF p0 = coordsToPixels((i0 - 0.5) * m_sx, (j0 - 0.5) * m_sy);
	QPointF p1 = coordsToPixels((i1 + 0.5) * m_sx, (j1 + 0.5) * m_sy);
	QRect src(i0, j0, i1 - i0 + 1, j1 - j0 + 1);
	painter->save();
	painter->setRenderHint(QPainter::SmoothPixmapTransform, false);
	painter->translate(p0);
	painter->scale(p1.x() >= p0.x() ? 1.0 : -1.0, p1.y() >= p0.y() ? 1.0 : -1.0);
	painter->drawImage(QRectF(0, 0, std::fabs(p1.x() - p0.x()), std::fabs(p1.y() - p0.y())), m_image, src);
	painter->restore();
}

} // namespace qtfigure
