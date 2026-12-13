/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

qtf_plottables.h (internal): QCustomPlot plottables written for qtfigure.
- bar_plottable: bars with the geometry and the four styles of marker_draw_opencv (bars between the midpoints of
  neighbouring x, so uneven spacing works; QCPBars has one fixed width).
- rgb_image_plottable: 2- or 3-channel images (window_display_opencv with dimc > 1), drawn from a QImage; only the
  visible part of the image is drawn.
*/
#ifndef QTFIGURE_QTF_PLOTTABLES_H
#define QTFIGURE_QTF_PLOTTABLES_H

#include "qcustomplot.h"

#include <vector>

namespace qtfigure {

/*!QCPColorMap that draws a reversed axis (images: row 0 at the top) with a painter transform instead of
QImage::mirrored(), which copied the whole colour image at every replot (4096 x 4096: 64 MB, 14-29 ms per replot).
Vector output (PDF, SVG) and vertical key axes use the original QCPColorMap::draw.
After changing cells, call mark_data_changed() (the "modified" flag of QCPColorMapData is private to QCPColorMap).*/
class colour_map_plottable : public QCPColorMap
{
	Q_OBJECT
public:
	colour_map_plottable(QCPAxis *key_axis, QCPAxis *value_axis) : QCPColorMap(key_axis, value_axis) {}
	void mark_data_changed() { m_dirty = true; }
protected:
	void draw(QCPPainter *painter) override;
private:
	bool m_dirty = true;
};

class bar_plottable : public QCPAbstractPlottable
{
	Q_OBJECT
public:
	bar_plottable(QCPAxis *key_axis, QCPAxis *value_axis);
	void set_data(const std::vector<double> &x, const std::vector<double> &y);
	void set_bar_type(int type) { m_bar_type = type; }
	int bar_type() const { return m_bar_type; }
	double selectTest(const QPointF &pos, bool onlySelectable, QVariant *details = nullptr) const override;
	QCPRange getKeyRange(bool &foundRange, QCP::SignDomain inSignDomain = QCP::sdBoth) const override;
	QCPRange getValueRange(bool &foundRange, QCP::SignDomain inSignDomain = QCP::sdBoth, const QCPRange &inKeyRange = QCPRange()) const override;
	/*!left and right edge of bar k (data coordinates)*/
	void bar_edges(size_t k, double &left, double &right) const;
	size_t size() const { return m_x.size(); }
protected:
	void draw(QCPPainter *painter) override;
	void drawLegendIcon(QCPPainter *painter, const QRectF &rect) const override;
private:
	std::vector<double> m_x, m_y;
	int m_bar_type;
};

class rgb_image_plottable : public QCPAbstractPlottable
{
	Q_OBJECT
public:
	rgb_image_plottable(QCPAxis *key_axis, QCPAxis *value_axis);
	/*!image: pixel (i, j) at image.pixel(i, j); pixel centres at (i sx, j sy)*/
	void set_image(const QImage &image, double sx, double sy);
	const QImage &image() const { return m_image; }
	double selectTest(const QPointF &pos, bool onlySelectable, QVariant *details = nullptr) const override;
	QCPRange getKeyRange(bool &foundRange, QCP::SignDomain inSignDomain = QCP::sdBoth) const override;
	QCPRange getValueRange(bool &foundRange, QCP::SignDomain inSignDomain = QCP::sdBoth, const QCPRange &inKeyRange = QCPRange()) const override;
protected:
	void draw(QCPPainter *painter) override;
	void drawLegendIcon(QCPPainter *, const QRectF &) const override {}
private:
	QImage m_image;
	double m_sx, m_sy;
};

} // namespace qtfigure

#endif
