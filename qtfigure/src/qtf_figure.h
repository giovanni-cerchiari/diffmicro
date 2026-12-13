/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

qtf_figure.h: class figure, the Qt successor of window_display_opencv (display_opencv/window_display_opencv.h).
A figure shows an image bound to external memory (1 to 3 channels of doubles) and/or curves, bar plots and texts,
with regions of interest drawn by the user. See README.md for the mapping from the OpenCV library.

Thread model: every method must be called in the GUI thread (the thread of the QApplication), except
notify_data_updated() and post_image(), which may be called from any thread (see their comments).
*/
#ifndef QTFIGURE_QTF_FIGURE_H
#define QTFIGURE_QTF_FIGURE_H

#include <QWidget>
#include <QPointer>

#include <atomic>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "qtf_items.h"
#include "qtf_math.h"

class QCustomPlot;
class QCPColorMap;
class QCPColorScale;
class QCPCurve;
class QCPErrorBars;
class QCPAbstractItem;
class QCPLayer;
class QLabel;
class QToolBar;
class QTabWidget;
class QAction;
class QActionGroup;
class QComboBox;
class QMouseEvent;
class QWheelEvent;
class QKeyEvent;

namespace qtfigure {

class bar_plottable;
class colour_map_plottable;
class rgb_image_plottable;
class contrast_panel;
class roi_panel;
class analysis_panel;
class frame_player;

/*!Colour maps (window_display_opencv had grayscale or cv::COLORMAP_JET).*/
enum colormap
{
	COLORMAP_GREY = 0,
	COLORMAP_JET = 1,
	COLORMAP_VIRIDIS = 2,
	COLORMAP_MAGMA = 3,
	COLORMAP_HOT = 4,
	COLORMAP_THERMAL = 5,
	COLORMAP_POLAR = 6,
	COLORMAP_SPECTRUM = 7,
	COLORMAP_COUNT = 8
};
const char *colormap_name(int cmap);

/*!How the intensity range of the image is chosen (contrast panel).*/
enum scale_mode
{
	SCALE_AUTO = 0,        //!<minimum and maximum of the data, then the sub-range of the min-max trackbar
	SCALE_MANUAL = 1,      //!<fixed minimum and maximum (intensity_scale(false, min, max))
	SCALE_PERCENTILE = 2   //!<low / high percentiles of the data (histogram), then the trackbar sub-range
};

/*!Mouse modes (mouse_mode_opencv).*/
enum mouse_mode
{
	MOUSE_DRAWING = 0,
	MOUSE_PLOT = 1
};

/*!Tool used by a plain left drag in drawing mode. The modifiers of the OpenCV library always work:
Ctrl = rectangle, Shift + click = iso-value contour, Ctrl + Shift + click = manual point.*/
enum roi_tool
{
	TOOL_CIRCLE = 0,
	TOOL_RECTANGLE = 1,
	TOOL_POLYGON = 2,   //!<freehand closed contour
	TOOL_CONTOUR = 3,   //!<click: iso-value contour at the value under the cursor
	TOOL_POINTS = 4     //!<click: manual point (Backspace removes the last, Enter commits)
};

/*!Statistics of one curve (scatter) or bar plot inside a region drawn on a plot figure (figure::roi_curve_statistics):
the data points (x, y finite) whose position is inside the region (same rules as pixels: boundary included; on log
axes the polygon test is made in log coordinates, as the polygon is drawn), the mean and standard deviation of their y
values (population, as roi_stats) and the range of their x values.*/
struct curve_region_stats
{
	std::string label;        //!<label of the curve, or "curve N" / "bars N"
	std::uint64_t n = 0;      //!<data points inside
	double mean_y = 0.0, stddev_y = 0.0;
	double x_min = 0.0, x_max = 0.0;
};

/*!Input of an analysis plug-in (successor of analysis_opencv): the image (one channel) and the region of interest.*/
struct analysis_input
{
	const double *data = nullptr;
	image_geometry geometry;
	unsigned int channel = 0;
	/*!selected region (nullptr: none / whole image)*/
	const roi *region = nullptr;
	/*!pixels of the region (whole image if region is nullptr or has no area), row major*/
	std::vector<std::uint64_t> pixels;
	roi_stats stats;
};
/*!Result shown in the analysis panel: key / value lines and an optional curve.*/
struct analysis_result
{
	std::vector<std::pair<std::string, std::string>> values;
	std::vector<double> curve_x, curve_y;
	std::string curve_xlabel, curve_ylabel;
	bool curve_log_y = false;
	std::string error;
};
using analysis_function = std::function<analysis_result(const analysis_input &)>;

class figure : public QWidget
{
	Q_OBJECT
public:
	figure(const std::string &name, int id, QWidget *parent = nullptr);
	~figure() override;

	// ---- identification (window_display_opencv::name, id) --------------------------------------------------
	const std::string &name() const { return m_name; }
	int id() const { return m_id; }

	// ---- image binding and display (window_display_opencv) -----------------------------------------------
	/*!Size of the plot area in screen pixels (create_display_window).*/
	void create_display_window(unsigned int display_dimx, unsigned int display_dimy);
	/*!Binds the display to external memory: dimx x dimy doubles, row major (pixel (i, j) at img[j * dimx + i]).
	Nothing is copied: the memory is read at every show() / refresh() and must stay valid until unbind(), another
	bind() of the channel, or the destruction of the figure. Channels 0..2 (1: colour map, 2: colour map of
	channel 1 weighted by channel 0, or red/green; 3: RGB). img == nullptr is ignored (as in the original).*/
	void bind(unsigned int dimx, unsigned int dimy, const double *img, unsigned int channel = 0);
	void unbind();
	/*!auto_scale true: automatic range (SCALE_AUTO); false: fixed [min, max] (SCALE_MANUAL).
	(In window_display_opencv the min/max given here were overwritten by the trackbar; here they are used.)*/
	void intensity_scale(bool auto_scale = true, double min = 0, double max = 0);
	/*!Reads the bound memory and the curves again, redraws and makes the window visible.*/
	void show();
	/*!As show() without changing the visibility (for figures inside other widgets and for offscreen use).*/
	void refresh();
	/*!Physical size of one pixel (units per pixel); scale <= 1e-10 in absolute value -> 1 (as the original).*/
	void setscale(double scalex, double scaley);
	/*!Physical units per screen pixel of the plot area; the visible range starts at the current lower bound.*/
	void setdisplayscale(double disp_scalex, double disp_scaley);
	/*!Visible area in data coordinates (corner order free).*/
	void set_display_area(const double top_left[], const double bottom_right[]);
	/*!zoom > 1 enlarges (about the centre of the view)*/
	void zoom(double zoomx, double zoomy);
	void movewindow(int x, int y);
	/*!fractions of the screen (0..1)*/
	void movewindow(float x, float y);
	/*!Toggles the direction of the y axis. Images start with y downwards (row 0 at the top), plots with y upwards.*/
	void y_flip();
	void set_y_up(bool up);
	bool y_up() const { return m_y_up; }
	/*!Saves what is displayed: format from the extension: .png .jpg .bmp (raster), .pdf, .svg (vector).
	width/height 0: current size.*/
	bool save_display(const std::string &filename, int width = 0, int height = 0);

	double scalex() const { return m_scale[0]; }
	double scaley() const { return m_scale[1]; }
	double display_scalex() const;
	double display_scaley() const;
	int display_dimx() const;
	int display_dimy() const;
	unsigned int dimx() const { return m_dimx; }
	unsigned int dimy() const { return m_dimy; }
	unsigned int n_channels() const { return m_dimc; }
	const double *image(unsigned int channel = 0) const { return channel < 3 ? m_image[channel] : nullptr; }
	/*!minimum / maximum (finite values) of channel 0*/
	double minval() const;
	double maxval() const;
	image_geometry geometry() const;

	// ---- intensity scale and colours (window_control_opencv, minmax_trackbar) ------------------------------
	void set_scale_mode(int mode);
	int get_scale_mode() const { return m_scale_mode; }
	void set_manual_range(double mn, double mx);
	void set_percentiles(double p_low, double p_high);
	void get_percentiles(double &p_low, double &p_high) const { p_low = m_percentile[0]; p_high = m_percentile[1]; }
	minmax_trackbar_state &trackbar() { return m_trackbar; }
	void set_trackbar(int lo, int hi);
	/*!The range of the colour scale as last applied (after show()/refresh()).*/
	void current_range(double &mn, double &mx) const { mn = m_range[0]; mx = m_range[1]; }
	/*!Finite minimum and maximum of the data (all channels) at the last show() / refresh().*/
	void data_range(double &mn, double &mx) const { mn = m_data_range[0]; mx = m_data_range[1]; }
	/*!Applies changes of the intensity scale and colours (scale mode, trackbar, manual range, percentiles, colour map)
	without reading the bound memory again (faster than refresh() for large images).*/
	void update_colours();
	/*!The automatic range before the trackbar (data min/max, or percentiles).*/
	void base_range(double &mn, double &mx) const { mn = m_base_range[0]; mx = m_base_range[1]; }
	void set_colormap(int cmap);
	int get_colormap() const { return m_colormap; }
	void show_colour_bar(bool on);
	bool colour_bar_shown() const { return m_colour_bar_on; }
	/*!Square pixels (default true for images): enforced when the view is reset and when the widget is resized.*/
	void set_keep_aspect(bool on);
	/*!Shows the whole image (or all the curves). Until the user zooms or pans, the image is fitted again when
	the plot area changes size.*/
	void reset_view(bool update_layout = true);

	// ---- plots (figure_opencv: plot, add_axes_and_legend, get_axes; overlay_opencv: text) -----------------
	/*!Adds a curve; the figure takes ownership (as overlay lists did). Returns the stored object: change it and call
	show() to redraw. The first plot on a figure without image sets y upwards (as plot() of the OpenCV library).*/
	scatter *plot(scatter *s);
	scatter *plot(const scatter &s);
	barplot *plot(barplot *b);
	barplot *plot(const barplot &b);
	text_overlay *add_text(text_overlay *t);
	text_overlay *add_text(const text_overlay &t);
	axes &get_axes() { return m_axes; }
	void set_log_x(bool on);
	void set_log_y(bool on);
	bool log_x() const { return m_log[0]; }
	bool log_y() const { return m_log[1]; }
	/*!View fitted to the given points (adapt_plot_area_to_function), 5% margin.*/
	void adapt_plot_area_to_function(unsigned int dimpoint, const double *x, const double *y);
	const std::list<std::unique_ptr<scatter>> &scatters() const { return m_scatters; }
	const std::list<std::unique_ptr<barplot>> &barplots() const { return m_barplots; }
	const std::list<std::unique_ptr<text_overlay>> &texts() const { return m_texts; }
	void clear_plots();

	// ---- regions of interest and marks (overlay_opencv, mouse_opencv, window_history_opencv) -------------
	int add_circle(double cx, double cy, double r);
	int add_rectangle(double x0, double y0, double x1, double y1);
	int add_polygon(const std::vector<point> &vertices);
	int add_points(const std::vector<point> &pts);
	/*!iso-value contour at val over channel 0 (equipoints; deviation < 0: estimated). -1 if no image.*/
	int add_contour(double val, double deviation = -1.0);
	/*!iso-value contour at the value of the pixel under (x, y) (shift + click)*/
	int add_contour_at(double x, double y);
	/*!read-out mark at (x, y) (plot-mode click); for curves the point snaps to the nearest data point*/
	int pin_point(double x, double y);
	const std::vector<roi> &rois() const { return m_rois; }
	roi *find_roi(int id);
	/*!moves point k of an ROI (editing) / the whole ROI*/
	bool move_roi_point(int id, size_t k, double x, double y);
	bool translate_roi(int id, double dx, double dy);
	/*!Removes an ROI, a curve, a bar plot or a text by its overlay id (see overlay_ids()).*/
	bool erase_overlay(int id);
	void clear_rois();
	/*!Pixels inside an ROI (rules in qtf_math.h); empty for ROIs without area.*/
	std::vector<std::uint64_t> roi_pixels(int id) const;
	roi_stats roi_statistics(int id, unsigned int channel = 0) const;
	/*!Fits a circle to the points of a contour / points / polygon ROI and adds it; returns the id or -1.
	(right click on a contour in window_history_opencv)*/
	int fit_circle(int roi_id);
	/*!Actions offered by the right-click menu of the ROI list (successor of the replaceable function pointer
	history_right_click_on_contour of window_history_opencv; "fit circle" is always there for point sets).*/
	using roi_action = std::function<void(figure &, int roi_id)>;
	void register_roi_action(const std::string &name, roi_action fn);
	const std::vector<std::pair<std::string, roi_action>> &roi_actions() const { return m_roi_actions; }
	void select_roi(int id);
	int selected_roi() const { return m_selected_roi; }
	/*!Regions under a position of the plot widget (pixels), topmost (most recently created) first: inside a circle,
	rectangle or freehand contour, or within a few pixels of its outline; for contours, point sets and pinned marks
	within a few pixels of a point. Empty while the drawings are hidden.*/
	std::vector<int> rois_at(const QPointF &widget_pos) const;
	/*!The right-click menu of a region (also the one of the ROI list): "fit circle" for point sets, the actions of
	register_roi_action, "delete". For curves / bars / texts of the list: "delete" only. Blocks until closed.*/
	void exec_roi_menu(int id, const QPoint &global_pos);
	/*!Per curve / bar plot statistics of the data points inside a region with an area (circle, rectangle,
	freehand contour); used on plot figures (figures without an image), shown in the ROI list.*/
	std::vector<curve_region_stats> roi_curve_statistics(int id) const;
	/*!A figure without a bound image (curves / bars only): no circle and no iso-value tool, no Contrast and Analysis
	tabs; regions give curve statistics (roi_curve_statistics).*/
	bool plot_figure() const { return 0 == m_dimc; }
	/*!true if the tool is offered on this figure (circle and iso-value tools: image figures only)*/
	bool tool_available(int tool) const;
	/*!Shows / hides all the drawn items (ID_BUTTON_OVERLAY "drawings")*/
	void set_overlays_visible(bool on);
	bool overlays_visible() const { return m_overlays_visible; }
	/*!overlay id of curves / bar plots / texts (they share the numbering with the ROIs)*/
	int overlay_id(const void *item) const;

	// ---- manual points (mouse_opencv::manual_points, keyboard_opencv Backspace / Enter) -------------------
	void add_pending_point(double x, double y);
	void remove_last_pending_point();
	/*!Enter: the pending points become an ROI_POINTS (id returned, -1 if none)*/
	int commit_pending_points();
	const std::vector<point> &pending_points() const { return m_pending; }

	// ---- mouse and keyboard --------------------------------------------------------------------------------
	void set_mouse_mode(int mode);
	int get_mouse_mode() const { return m_mouse_mode; }
	void set_roi_tool(int tool);
	int get_roi_tool() const { return m_tool; }

	// ---- read-out ------------------------------------------------------------------------------------------
	/*!Value of a channel under (x, y) (data coordinates); i, j: pixel. false outside the image.*/
	bool value_at(double x, double y, double &value, unsigned int channel = 0, int *i = nullptr, int *j = nullptr) const;
	/*!Text of the status line for the point (x, y): "x = .., y = .. [i, j] value" (images) or "x = .., y = .." */
	std::string cursor_text(double x, double y) const;
	/*!Current text of the status line*/
	std::string status_text() const;
	/*!Called on every mouse move over the plot with the data coordinates (successor of handle_on_matrix_callback).
	Not called while the figure is paused (F2), as the original.*/
	using cursor_callback = std::function<void(figure &, double x, double y)>;
	void set_cursor_callback(cursor_callback cb) { m_cursor_cb = std::move(cb); }

	// ---- snapshot, pause (keyboard_opencv F1 / F2) ---------------------------------------------------------
	/*!Saves <snapshot_folder>snapshotNNN.<snapshot_format> and increments the global counter; returns the file name.*/
	std::string snapshot();
	/*!While paused, notify_data_updated() / post_image() / refresh from a frame player are kept and applied
	when the pause ends; the cursor callback is not called.*/
	void set_paused(bool on);
	bool paused() const { return m_paused; }

	// ---- live updates from other threads -------------------------------------------------------------------
	/*!Thread-safe: asks the GUI thread to re-read the bound memory and redraw (queued; several calls before the
	redraw give one redraw). The caller must keep the bound memory valid; values written while the GUI thread
	reads them may be shown half updated (use post_image for a consistent frame).*/
	void notify_data_updated();
	/*!Thread-safe: hands a copy of a frame (channel 0) to the GUI thread, which binds it (memory owned by the figure)
	and redraws. The figure must not be deleted while other threads may call this.*/
	void post_image(unsigned int dimx, unsigned int dimy, std::vector<double> data);
	/*!Number of redraws done (for tests and statistics).*/
	unsigned long long refresh_count() const { return m_refresh_count; }

	// ---- analysis plug-ins (analysis_opencv) ----------------------------------------------------------------
	void register_analysis(const std::string &name, analysis_function fn);
	std::vector<std::string> analysis_names() const;
	/*!Runs an analysis on channel 0 and the ROI roi_id (-1: selected ROI, or whole image if none). The result
	is also shown in the analysis panel.*/
	analysis_result run_analysis(const std::string &name, int roi_id = -1);

	// ---- frame player (volume_movie) ----------------------------------------------------------------------
	/*!Creates (once) and returns the frame player shown under the plot.*/
	frame_player *player();

	// ---- widgets ----------------------------------------------------------------------------------------
	QCustomPlot *plot_widget() const { return m_plot; }
	contrast_panel *contrast() const { return m_contrast; }
	roi_panel *rois_panel() const { return m_roi_panel; }
	analysis_panel *analysis() const { return m_analysis; }
	/*!the side panel: tabs "Contrast", "ROIs", "Analysis"*/
	QTabWidget *side_panel() const { return m_side; }
	void show_side_panel(bool on);
	bool side_panel_shown() const;
	/*!Pixel position in the plot widget of data coordinates (for tests and event simulation).*/
	QPointF data_to_widget(double x, double y) const;
	void widget_to_data(const QPointF &p, double &x, double &y) const;

signals:
	void cursor_moved(double x, double y);
	void overlays_changed();
	void data_refreshed();
	void escape_pressed();
	void key_pressed(int key);
	void activated(qtfigure::figure *f);

protected:
	bool eventFilter(QObject *obj, QEvent *ev) override;
	void keyPressEvent(QKeyEvent *ev) override;
	void resizeEvent(QResizeEvent *ev) override;

private:
	void build_ui();
	void apply_image();
	void apply_range();
	void apply_colour_bar();
	void compute_ranges(bool data_changed);
	void apply_plots();
	void apply_axes();
	void rebuild_overlay_items();
	void update_status(double x, double y);
	void enforce_aspect();
	void zoom_at(double factor, double px, double py);
	int new_overlay_id() { return m_next_overlay_id++; }
	void emit_overlays_changed();
	bool handle_mouse_press(QMouseEvent *ev);
	bool handle_mouse_move(QMouseEvent *ev);
	bool handle_mouse_release(QMouseEvent *ev);
	bool handle_wheel(QWheelEvent *ev);
	bool find_handle(const QPointF &pix, int &roi_id, int &k) const;
	void click_select(const QPointF &pix);
	void right_click(const QPointF &pix, const QPoint &global_pos);
	void update_figure_kind();
	int effective_tool() const;
	bool handle_key(int key);
	void replot_queued();
	void replot_now();
	QColor next_colour();

	std::string m_name;
	int m_id;

	// image
	unsigned int m_dimx = 0, m_dimy = 0, m_dimc = 0;
	const double *m_image[3] = { nullptr, nullptr, nullptr };
	std::vector<double> m_owned_frame;   // post_image
	double m_scale[2] = { 1.0, 1.0 };
	bool m_y_up = false;
	bool m_y_up_set = false;
	bool m_keep_aspect = true;
	bool m_view_initialised = false;
	bool m_panel_auto_opened = false;
	bool m_user_view = false;
	QSize m_fit_size;
	unsigned int m_view_dims[2] = { 0, 0 };

	// intensity
	int m_scale_mode = SCALE_AUTO;
	double m_manual[2] = { 0.0, 1.0 };
	double m_percentile[2] = { 1.0, 99.0 };
	minmax_trackbar_state m_trackbar;
	double m_base_range[2] = { 0.0, 1.0 };
	double m_data_range[2] = { 0.0, 1.0 };
	double m_range[2] = { 0.0, 1.0 };
	int m_colormap = COLORMAP_GREY;
	bool m_colour_bar_on = true;

	// plots
	std::list<std::unique_ptr<scatter>> m_scatters;
	std::list<std::unique_ptr<barplot>> m_barplots;
	std::list<std::unique_ptr<text_overlay>> m_texts;
	std::vector<std::pair<const void *, int>> m_item_ids;
	axes m_axes;
	bool m_log[2] = { false, false };
	int m_colour_index = 0;

	// ROIs
	std::vector<roi> m_rois;
	std::vector<point> m_pending;
	int m_next_overlay_id = 1;
	int m_selected_roi = -1;
	bool m_overlays_visible = true;

	// interaction
	int m_mouse_mode = MOUSE_DRAWING;
	int m_tool = TOOL_CIRCLE;
	enum drag_kind { DRAG_NONE, DRAG_PAN, DRAG_NEW_CIRCLE, DRAG_NEW_RECT, DRAG_NEW_POLYGON, DRAG_EDIT, DRAG_ZOOM_RECT, DRAG_PLOT_CLICK,
		DRAG_RIGHT_CLICK };
	drag_kind m_drag = DRAG_NONE;
	QPointF m_press_pix;
	double m_max_move = 0.0;          // largest distance (pixels) from the press during the drag
	QPointF m_last_click_pix{ -1e9, -1e9 };  // last selecting click (repeated click: next region underneath)
	int m_kind = -1;                  // 0 plot figure, 1 image figure (update_figure_kind)
	double m_press_data[2] = { 0, 0 };
	double m_press_range_x[2] = { 0, 0 }, m_press_range_y[2] = { 0, 0 };
	int m_edit_roi = -1;
	int m_edit_k = -1;
	std::vector<point> m_drawing;    // shape being drawn
	int m_drawing_type = -1;
	double m_last_cursor[2] = { 0, 0 };
	std::string m_status;
	cursor_callback m_cursor_cb;
	bool m_paused = false;
	bool m_pending_refresh = false;

	// threads
	std::atomic<bool> m_update_queued{ false };
	std::mutex m_post_mutex;
	std::vector<double> m_posted;
	unsigned int m_posted_dims[2] = { 0, 0 };
	bool m_have_posted = false;
	unsigned long long m_refresh_count = 0;

	// analysis
	std::vector<std::pair<std::string, analysis_function>> m_analyses;
	std::vector<std::pair<std::string, roi_action>> m_roi_actions;

	// widgets
	QCustomPlot *m_plot = nullptr;
	colour_map_plottable *m_cmap = nullptr;
	QCPColorScale *m_colour_scale = nullptr;
	bool m_colour_scale_in_layout = false;
	rgb_image_plottable *m_rgb = nullptr;
	std::vector<std::pair<scatter *, QCPCurve *>> m_curve_map;
	std::vector<std::pair<scatter *, std::pair<QCPErrorBars *, QCPErrorBars *>>> m_errbar_map;
	std::vector<std::pair<barplot *, bar_plottable *>> m_bar_map;
	std::vector<QCPAbstractItem *> m_text_items;
	std::vector<QCPAbstractItem *> m_overlay_items;
	std::vector<QCPCurve *> m_overlay_curves;
	QCPAbstractItem *m_zoom_rect = nullptr;
	QLabel *m_status_label = nullptr;
	QToolBar *m_toolbar = nullptr;
	QTabWidget *m_side = nullptr;
	contrast_panel *m_contrast = nullptr;
	roi_panel *m_roi_panel = nullptr;
	analysis_panel *m_analysis = nullptr;
	frame_player *m_player = nullptr;
	QAction *m_act_mode = nullptr;
	QAction *m_act_overlays = nullptr;
	QAction *m_act_pause = nullptr;
	QAction *m_act_flip = nullptr;
	QAction *m_act_panel = nullptr;
	QActionGroup *m_tool_group = nullptr;

	friend class contrast_panel;
	friend class roi_panel;
	friend class analysis_panel;
	friend class frame_player;
};

/*!Snapshot settings (keyboard_opencv: snapshot_folder, snapshot_sequential_number). Format: "png" (default),
"bmp", "jpg", "pdf" or "svg".*/
extern std::string snapshot_folder;
extern unsigned int snapshot_sequential_number;
extern std::string snapshot_format;

/*!Built-in analyses: "integrator" (sum over the ROI), "averager" (mean, std dev, n), "angular average"
(azimuthal average around the centre of the selected circle, up to its radius; curve), "histogram" (curve).*/
void register_builtin_analyses(figure &f);

} // namespace qtfigure

#endif
