/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

qtf_panels.h: the panels of a figure.
- range_slider: the min-max trackbar (minmax_trackbar_opencv): handles for minimum, middle (moves both) and maximum.
- contrast_panel: intensity scale and colours (successor of window_control_opencv): auto / manual / percentile,
  min and max, trackbar, colour map, colour bar, histogram of the data with the current range.
- roi_panel: list of the drawn items (successor of window_history_opencv): statistics, delete, fit circle.
- analysis_panel: the analysis plug-ins (successor of analysis_opencv) and their results.
- frame_player: frame slider, play / pause and frame rate for a 3-D stack (successor of volume_movie).
*/
#ifndef QTFIGURE_QTF_PANELS_H
#define QTFIGURE_QTF_PANELS_H

#include <QWidget>

#include <functional>
#include <vector>

#include "qtf_math.h"

class QComboBox;
class QDoubleSpinBox;
class QSpinBox;
class QCheckBox;
class QLabel;
class QPushButton;
class QTreeWidget;
class QTableWidget;
class QSlider;
class QTimer;
class QCustomPlot;
class QCPGraph;
class QCPItemStraightLine;

namespace qtfigure {

class figure;
struct text_overlay;

class range_slider : public QWidget
{
	Q_OBJECT
public:
	explicit range_slider(QWidget *parent = nullptr);
	const minmax_trackbar_state &state() const { return m_state; }
	/*!number of steps of the full range (value[0] of minmax_trackbar)*/
	void set_steps(int steps);
	void set_values(int lo, int hi);
	QSize sizeHint() const override;
	QSize minimumSizeHint() const override;
signals:
	void values_changed(int lo, int hi);
protected:
	void paintEvent(QPaintEvent *) override;
	void mousePressEvent(QMouseEvent *ev) override;
	void mouseMoveEvent(QMouseEvent *ev) override;
	void mouseReleaseEvent(QMouseEvent *ev) override;
private:
	int value_at(double px) const;
	double pos_of(int v) const;
	minmax_trackbar_state m_state;
	int m_handle = -1;   // 1 min, 2 middle, 3 max (as minmax_trackbar)
	int m_press_value = 0;
	int m_press_lo = 0, m_press_hi = 0;
};

class contrast_panel : public QWidget
{
	Q_OBJECT
public:
	explicit contrast_panel(figure *f);
	/*!reads the state of the figure into the widgets (after show / refresh); data_changed: also the histogram*/
	void sync_from_figure(bool data_changed = true);
	range_slider *slider() const { return m_slider; }
	QCustomPlot *histogram_plot() const { return m_hist; }
private:
	void apply_to_figure();
	figure *m_fig;
	bool m_updating = false;
	QComboBox *m_mode;
	QDoubleSpinBox *m_min, *m_max;
	QDoubleSpinBox *m_plow, *m_phigh;
	QSpinBox *m_steps;
	range_slider *m_slider;
	QComboBox *m_cmap;
	QCheckBox *m_colour_bar;
	QLabel *m_info;
	QCustomPlot *m_hist;
	QCPGraph *m_hist_graph;
	QCPItemStraightLine *m_line_lo, *m_line_hi;
};

class roi_panel : public QWidget
{
	Q_OBJECT
public:
	explicit roi_panel(figure *f);
	void sync_from_figure();
	QTreeWidget *tree() const { return m_tree; }
	/*!overlay id of the selected row, -1 if none*/
	int selected_id() const;
private:
	void delete_selected();
	void fit_selected();
	void context_menu(const QPoint &pos);
	figure *m_fig;
	QTreeWidget *m_tree;
	QPushButton *m_delete, *m_fit, *m_clear;
	QLabel *m_help = nullptr;
	bool m_updating = false;
};

class analysis_panel : public QWidget
{
	Q_OBJECT
public:
	explicit analysis_panel(figure *f);
	void sync_from_figure();
	void show_result(const std::string &name, const struct analysis_result &r);
	/*!re-runs the selected analysis if "auto" is checked (after data or ROI changes)*/
	void auto_run();
	QComboBox *choice() const { return m_choice; }
	QTableWidget *table() const { return m_table; }
private:
	figure *m_fig;
	QComboBox *m_choice;
	QPushButton *m_run;
	QCheckBox *m_auto;
	QTableWidget *m_table;
	QCustomPlot *m_curve;
};

class frame_player : public QWidget
{
	Q_OBJECT
public:
	explicit frame_player(figure *f);
	/*!3-D stack in memory: channel c of frame k at vol[c] + k * dimx * dimy (volume_movie). Not copied.*/
	void set_stack(unsigned int dimx, unsigned int dimy, unsigned int dimz, unsigned int n_channels, const double *const *vol);
	/*!Frames provided by a function (e.g. read from disk on demand): called with the frame index, it must bind the
	figure (or update the bound memory); the player then refreshes the figure.*/
	void set_frame_source(unsigned int n_frames, std::function<void(unsigned int)> load);
	unsigned int frame() const { return m_frame; }
	unsigned int n_frames() const { return m_n; }
	void set_frame(unsigned int k);
	void next();
	void previous();
	void play();
	void pause();
	bool playing() const;
	void set_frame_rate(double fps);
	double frame_rate() const { return m_fps; }
	/*!at the end: start again (true, default) or stop*/
	void set_loop(bool on) { m_loop = on; }
	/*!label shown on the image, "t = <frame>" by default (the text of volume_movie); "" for none*/
	void set_label_format(const std::string &prefix) { m_prefix = prefix; }
signals:
	void frame_changed(unsigned int k);
private:
	void tick();
	void update_widgets();
	figure *m_fig;
	unsigned int m_dimx = 0, m_dimy = 0, m_n = 0, m_nch = 0;
	std::vector<const double *> m_vol;
	std::function<void(unsigned int)> m_load;
	unsigned int m_frame = 0;
	double m_fps = 10.0;
	bool m_loop = true;
	std::string m_prefix = "t = ";
	text_overlay *m_text = nullptr;
	QSlider *m_slider;
	QSpinBox *m_spin;
	QPushButton *m_play;
	QDoubleSpinBox *m_rate;
	QTimer *m_timer;
	bool m_updating = false;
};

} // namespace qtfigure

#endif
