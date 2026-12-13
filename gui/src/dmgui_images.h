/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_images.h: image files of diffmicro read without OpenCV, and the image browser (files of path_images, frame
slider with images_interval and the valid-image flags, preview in a qtfigure figure).
*/
#ifndef DMGUI_IMAGES_H
#define DMGUI_IMAGES_H

#include <QString>
#include <QStringList>
#include <QVector>
#include <QWidget>

#include <cstdint>
#include <functional>
#include <vector>

class QLabel;
class QSpinBox;
class QPushButton;
class QTimer;
class QCheckBox;

namespace qtfigure { class figure; }

namespace dmgui {

//------------------------------------------------------------------------------------------------
// reading

/*!A grayscale image as diffmicro uses it: unsigned 16-bit values (8-bit images are widened, as diffmicro's
load_image does), row major (pixel (i, j) at pixels[j * dimx + i]).*/
struct image_data
{
	unsigned int dimx = 0, dimy = 0;
	/*!bits per pixel in the file: 8 or 16 (0 if unknown)*/
	int bits = 0;
	std::vector<std::uint16_t> pixels;
	/*!"tiff" or "png"*/
	QString format;
};

/*!Reads a TIFF / PNG image through QImageReader (Qt image-format plugins, libqtiff for TIFF), as diffmicro reads it with
OpenCV: 8 and 16-bit unsigned grayscale only (1-bit images become 0 / 255, as with OpenCV). Colour, palette,
grey + alpha, signed, 32-bit and floating-point images, and files that are not .tif / .tiff / .png
(dmf::is_image_file_name), are refused: returns false and sets error (naming the file), nothing is converted.*/
bool read_image_file(const QString &path, image_data &img, QString &error);

/*!Size and depth from the header only (no decoding), with the same type checks as read_image_file (those that the
header allows). bits: 8, 16, or 0 if not known.*/
bool read_image_size(const QString &path, unsigned int &dimx, unsigned int &dimy, int &bits, QString &error);

//------------------------------------------------------------------------------------------------
// frame strip

/*!A bar over all the image files of the folder: images_interval highlighted, files flagged invalid in the
valid-image file marked in red, the current file as a line. Click / drag: go to a file; drag the ends of the
interval: edit images_interval.*/
class frame_strip : public QWidget
{
	Q_OBJECT
public:
	explicit frame_strip(QWidget *parent = nullptr);
	/*!n files; valid: one flag per file (empty: no valid-image file)*/
	void set_files(int n, const QVector<bool> &valid);
	/*!interval of files, 1-based, inclusive (0 0: none shown)*/
	void set_interval(int first, int last);
	/*!current file, 0-based*/
	void set_current(int k);
	int current() const { return m_current; }
	int first() const { return m_first; }
	int last() const { return m_last; }
	QSize sizeHint() const override;
	QSize minimumSizeHint() const override;
	/*!file index (0-based) at the x position of the widget*/
	int index_at(double x) const;
	/*!x position (widget pixels) of the centre of a file*/
	double x_of(int k) const;

signals:
	void current_changed(int k);
	/*!the user moved an end of the interval (1-based)*/
	void interval_edited(int first, int last);

protected:
	void paintEvent(QPaintEvent *ev) override;
	void mousePressEvent(QMouseEvent *ev) override;
	void mouseMoveEvent(QMouseEvent *ev) override;
	void mouseReleaseEvent(QMouseEvent *ev) override;

private:
	int m_n = 0;
	QVector<bool> m_valid;
	int m_first = 0, m_last = 0;
	int m_current = 0;
	enum drag_t { DRAG_NONE, DRAG_CURRENT, DRAG_FIRST, DRAG_LAST } m_drag = DRAG_NONE;
};

//------------------------------------------------------------------------------------------------
// image browser

/*!Image files of path_images (the list of diffmicro: dmf::list_image_files), one shown at a time in a qtfigure
figure (contrast panel, colour maps, ROIs, cursor read-out, export).*/
class image_browser : public QWidget
{
	Q_OBJECT
public:
	explicit image_browser(QWidget *parent = nullptr);
	/*!files: full paths in diffmicro's order; valid: flags per file (empty if none); first / last: images_interval
	(1-based; 0 = first / last file). folder_text: shown above.*/
	void set_files(const QStringList &files, const QVector<bool> &valid, int first, int last, const QString &folder_text);
	void set_interval(int first, int last);
	/*!shows file k (0-based)*/
	void show_file(int k);
	int current() const;
	int n_files() const { return m_files.size(); }
	/*!the image shown (as read) and its values as doubles (bound to the figure)*/
	const image_data &image() const { return m_image; }
	const std::vector<double> &values() const { return m_values; }
	qtfigure::figure *fig() const { return m_fig; }
	frame_strip *strip() const { return m_strip; }
	QString info_text() const;

	/*!Copies a remote file to a local path (false and error on failure).*/
	using fetch_function = std::function<bool(const QString &remote, const QString &local, QString &error)>;
	/*!Remote images (paths of another computer, listed over ssh): a frame is shown once copied into cache_dir, on
	demand ("Fetch this frame") or at each frame change ("fetch on each change"). label: the computer, for the texts.
	An empty fetch function: local files (default).*/
	void set_remote(fetch_function fetch, const QString &cache_dir, const QString &label);
	bool remote() const { return (bool)(m_fetch_fn); }
	/*!local copy of a remote file in the cache folder*/
	QString cached_path(const QString &remote_file) const;
	/*!copies the file shown (remote) and shows it; false and the reason in info_text if it fails*/
	bool fetch_current();
	void set_fetch_on_change(bool on);

signals:
	/*!the user edited images_interval in the browser (1-based first, last)*/
	void interval_edited(int first, int last);

private:
	void update_labels();
	QStringList m_files;
	QVector<bool> m_valid;
	int m_first = 0, m_last = 0;
	image_data m_image;
	std::vector<double> m_values;
	QString m_error;
	QLabel *m_folder = nullptr;
	QLabel *m_info = nullptr;
	QLabel *m_interval = nullptr;
	frame_strip *m_strip = nullptr;
	QSpinBox *m_spin = nullptr;
	QPushButton *m_play = nullptr;
	QTimer *m_timer = nullptr;
	qtfigure::figure *m_fig = nullptr;
	bool m_first_show = true;
	fetch_function m_fetch_fn;
	QString m_cache_dir, m_remote_label;
	QPushButton *m_fetch = nullptr;
	QCheckBox *m_fetch_auto = nullptr;
	void show_image(const QString &local_file);
};

} // namespace dmgui

#endif
