/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_images.h"

#include "qtfigure.h"
#include "dmf_config.h"

#include <QCheckBox>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QImage>
#include <QImageReader>
#include <QLabel>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QSpinBox>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace dmgui {

//============================================================================================================
// reading

namespace {

const char *ACCEPTED = "diffmicro accepts 8 and 16-bit unsigned grayscale TIFF and PNG images only";

/*!Problem of a TIFF that Qt would read but diffmicro (OpenCV, IMREAD_UNCHANGED) refuses, from the tags of the first
IFD: more than one sample per pixel, palette, signed or floating-point samples, depths other than 1 / 8 / 16 bit.
Empty if none found (or not a classic TIFF: Qt decides).*/
QString tiff_problem(const QString &path)
{
	QFile f(path);
	if (!f.open(QIODevice::ReadOnly)) return QString();
	const QByteArray h = f.read(8);
	if (h.size() < 8) return QString();
	const bool le = (h[0] == 'I' && h[1] == 'I');
	if (!le && !(h[0] == 'M' && h[1] == 'M')) return QString();
	auto u16 = [le](const uchar *p) { return le ? (quint32)(p[0] | (p[1] << 8)) : (quint32)((p[0] << 8) | p[1]); };
	auto u32 = [le](const uchar *p) {
		return le ? ((quint32)(p[0]) | ((quint32)(p[1]) << 8) | ((quint32)(p[2]) << 16) | ((quint32)(p[3]) << 24))
			: (((quint32)(p[0]) << 24) | ((quint32)(p[1]) << 16) | ((quint32)(p[2]) << 8) | (quint32)(p[3]));
	};
	const uchar *hp = reinterpret_cast<const uchar *>(h.constData());
	if (u16(hp + 2) != 42) return QString(); // BigTIFF or not a TIFF
	if (!f.seek(u32(hp + 4))) return QString();
	const QByteArray nb = f.read(2);
	if (nb.size() < 2) return QString();
	const quint32 n = u16(reinterpret_cast<const uchar *>(nb.constData()));
	const QByteArray e = f.read((qint64)(n) * 12);
	if (e.size() < (qint64)(n) * 12) return QString();
	quint32 spp = 1, bits = 1, fmt = 1, photometric = 1;
	for (quint32 k = 0; k < n; ++k)
	{
		const uchar *p = reinterpret_cast<const uchar *>(e.constData()) + 12 * k;
		const quint32 tag = u16(p), type = u16(p + 2), count = u32(p + 4);
		// single SHORT / LONG values are stored in the entry; BitsPerSample with count > 1 comes with
		// SamplesPerPixel > 1, refused below anyway
		if (count != 1) continue;
		const quint32 val = (type == 3) ? u16(p + 8) : (type == 4 ? u32(p + 8) : 0);
		if (tag == 258) bits = val;
		else if (tag == 277) spp = val;
		else if (tag == 339) fmt = val;
		else if (tag == 262) photometric = val;
	}
	if (spp != 1) return QString("%1 samples per pixel (colour or grey + alpha image)").arg(spp);
	if (photometric == 3) return "palette (colour) image";
	if (fmt == 2) return QString("%1-bit signed pixels").arg(bits);
	if (fmt == 3) return QString("%1-bit floating-point pixels").arg(bits);
	if (bits != 1 && bits != 8 && bits != 16) return QString("%1-bit pixels").arg(bits);
	return QString();
}

QString format_name(QImage::Format f)
{
	switch (f)
	{
	case QImage::Format_Indexed8: return "palette image";
	case QImage::Format_RGB32: case QImage::Format_RGB888: case QImage::Format_BGR888: case QImage::Format_RGBX64:
		return "colour image";
	case QImage::Format_ARGB32: case QImage::Format_RGBA64: case QImage::Format_RGBA8888: return "colour or grey + alpha image";
	case QImage::Format_RGBX32FPx4: case QImage::Format_RGBA32FPx4: case QImage::Format_RGBX16FPx4: case QImage::Format_RGBA16FPx4:
		return "floating-point image";
	default: return QString("image of Qt format %1").arg((int)(f));
	}
}

/*!Checks that path names a TIFF / PNG and that the header describes a grayscale 8 / 16-bit unsigned image.*/
bool check_type(const QString &path, QImage::Format header_format, QString &error)
{
	if (!dmf::is_image_file_name(QFileInfo(path).fileName().toStdString()))
	{
		error = path + " : not a .tif / .tiff / .png file : " + ACCEPTED;
		return false;
	}
	if (dmf::image_file_type::tiff == dmf::image_file_type_of(path.toStdString()))
	{
		const QString p = tiff_problem(path);
		if (!p.isEmpty()) { error = path + " : " + p + " : " + ACCEPTED; return false; }
	}
	switch (header_format)
	{
	case QImage::Format_Invalid: // not known from the header: decided after reading
	case QImage::Format_Grayscale8: case QImage::Format_Grayscale16: case QImage::Format_Mono: case QImage::Format_MonoLSB:
		return true;
	default:
		error = path + " : " + format_name(header_format) + " : " + ACCEPTED;
		return false;
	}
}

} // namespace

bool read_image_file(const QString &path, image_data &img, QString &error)
{
	img = image_data();
	QImageReader reader(path);
	reader.setAutoTransform(false);
	// Qt refuses images above 256 MB by default (a 16k x 16k 8-bit RGBA): diffmicro images are smaller, keep a guard
	QImageReader::setAllocationLimit(2048);
	if (!check_type(path, reader.imageFormat(), error)) return false;
	QImage im;
	if (!reader.read(&im))
	{
		error = "cannot read " + path + " : " + reader.errorString();
		return false;
	}
	if (!check_type(path, im.format(), error)) return false;
	img.format = dmf::image_file_type::png == dmf::image_file_type_of(path.toStdString()) ? "png" : "tiff";
	img.dimx = (unsigned int)(im.width());
	img.dimy = (unsigned int)(im.height());
	img.pixels.resize((size_t)(img.dimx) * img.dimy);
	if (im.format() == QImage::Format_Grayscale16)
	{
		img.bits = 16;
		for (unsigned int j = 0; j < img.dimy; ++j)
			std::memcpy(&img.pixels[(size_t)(j) * img.dimx], im.constScanLine((int)(j)), img.dimx * sizeof(std::uint16_t));
		return true;
	}
	// 8 bit; 1-bit images become 0 / 255 as with OpenCV
	if (im.format() != QImage::Format_Grayscale8) im = im.convertToFormat(QImage::Format_Grayscale8);
	img.bits = 8;
	for (unsigned int j = 0; j < img.dimy; ++j)
	{
		const uchar *row = im.constScanLine((int)(j));
		for (unsigned int i = 0; i < img.dimx; ++i) img.pixels[(size_t)(j) * img.dimx + i] = row[i];
	}
	return true;
}

bool read_image_size(const QString &path, unsigned int &dimx, unsigned int &dimy, int &bits, QString &error)
{
	dimx = dimy = 0;
	bits = 0;
	QImageReader reader(path);
	if (!reader.canRead()) { error = "cannot read " + path + " : " + reader.errorString(); return false; }
	const QImage::Format f = reader.imageFormat();
	if (!check_type(path, f, error)) return false;
	const QSize s = reader.size();
	if (!s.isValid()) { error = "size of " + path + " unknown"; return false; }
	dimx = (unsigned int)(s.width());
	dimy = (unsigned int)(s.height());
	if (f == QImage::Format_Grayscale16) bits = 16;
	else if (f != QImage::Format_Invalid) bits = 8;
	return true;
}

//============================================================================================================
// frame_strip

frame_strip::frame_strip(QWidget *parent) : QWidget(parent)
{
	setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
	setMouseTracking(false);
	setToolTip("image files of path_images: click or drag to choose a file; drag the ends of the blue band to change "
		"images_interval; red marks: files flagged 0 in the valid-image file");
}

QSize frame_strip::sizeHint() const { return QSize(400, 34); }
QSize frame_strip::minimumSizeHint() const { return QSize(100, 34); }

void frame_strip::set_files(int n, const QVector<bool> &valid)
{
	m_n = std::max(0, n);
	m_valid = (valid.size() == m_n) ? valid : QVector<bool>();
	m_current = std::min(m_current, std::max(0, m_n - 1));
	update();
}

void frame_strip::set_interval(int first, int last)
{
	m_first = first;
	m_last = last;
	update();
}

void frame_strip::set_current(int k)
{
	if (m_n <= 0) return;
	k = std::max(0, std::min(m_n - 1, k));
	if (k == m_current) return;
	m_current = k;
	update();
	emit current_changed(k);
}

double frame_strip::x_of(int k) const
{
	const double w = width() - 12.0;
	if (m_n <= 1) return 6.0 + w / 2;
	return 6.0 + w * (k + 0.5) / m_n;
}

int frame_strip::index_at(double x) const
{
	if (m_n <= 0) return 0;
	const double w = std::max(1.0, width() - 12.0);
	const int k = (int)(std::floor((x - 6.0) / w * m_n));
	return std::max(0, std::min(m_n - 1, k));
}

void frame_strip::paintEvent(QPaintEvent *)
{
	QPainter p(this);
	p.setRenderHint(QPainter::Antialiasing, false);
	const QRect r = rect().adjusted(6, 8, -6, -8);
	p.fillRect(r, palette().color(QPalette::Base));
	p.setPen(palette().color(QPalette::Mid));
	p.drawRect(r.adjusted(0, 0, -1, -1));
	if (m_n <= 0) return;
	const double w = r.width();
	auto xpos = [&](double k) { return r.left() + w * k / m_n; };
	// images_interval
	if (m_first > 0 && m_last >= m_first)
	{
		const double x0 = xpos(m_first - 1), x1 = xpos(m_last);
		QColor band(70, 130, 220, 90);
		p.fillRect(QRectF(x0, r.top(), std::max(1.0, x1 - x0), r.height()), band);
		p.setPen(QPen(QColor(40, 90, 190), 2));
		p.drawLine(QPointF(x0, r.top() - 5), QPointF(x0, r.bottom() + 5));
		p.drawLine(QPointF(x1, r.top() - 5), QPointF(x1, r.bottom() + 5));
	}
	// invalid files: one mark per pixel column that holds at least one
	if (!m_valid.isEmpty())
	{
		p.setPen(QPen(QColor(210, 40, 40), 2));
		int last_col = -1;
		for (int k = 0; k < m_n; ++k)
		{
			if (m_valid[k]) continue;
			const int col = (int)(xpos(k + 0.5));
			if (col == last_col) continue;
			last_col = col;
			p.drawLine(col, r.center().y(), col, r.bottom());
		}
	}
	// current file
	const double xc = xpos(m_current + 0.5);
	p.setPen(QPen(palette().color(QPalette::Text), 2));
	p.drawLine(QPointF(xc, r.top() - 7), QPointF(xc, r.bottom() + 7));
}

void frame_strip::mousePressEvent(QMouseEvent *ev)
{
	if (m_n <= 0 || ev->button() != Qt::LeftButton) return;
	const double x = ev->position().x();
	m_drag = DRAG_CURRENT;
	if (m_first > 0 && m_last >= m_first)
	{
		const double r = width() - 12.0;
		const double x0 = 6.0 + r * (m_first - 1) / m_n, x1 = 6.0 + r * m_last / m_n;
		if (std::fabs(x - x0) <= 4 && std::fabs(x - x0) <= std::fabs(x - x1)) m_drag = DRAG_FIRST;
		else if (std::fabs(x - x1) <= 4) m_drag = DRAG_LAST;
	}
	if (m_drag == DRAG_CURRENT) set_current(index_at(x));
}

void frame_strip::mouseMoveEvent(QMouseEvent *ev)
{
	if (m_drag == DRAG_NONE) return;
	const int k = index_at(ev->position().x());
	if (m_drag == DRAG_CURRENT) set_current(k);
	else if (m_drag == DRAG_FIRST)
	{
		const int f = std::min(k + 1, m_last - 1);
		if (f >= 1 && f != m_first) { m_first = f; update(); emit interval_edited(m_first, m_last); }
	}
	else
	{
		const int l = std::max(k + 1, m_first + 1);
		if (l <= m_n && l != m_last) { m_last = l; update(); emit interval_edited(m_first, m_last); }
	}
}

void frame_strip::mouseReleaseEvent(QMouseEvent *)
{
	m_drag = DRAG_NONE;
}

//============================================================================================================
// image_browser

image_browser::image_browser(QWidget *parent) : QWidget(parent)
{
	QVBoxLayout *lay = new QVBoxLayout(this);
	m_folder = new QLabel(this);
	m_folder->setWordWrap(true);
	m_folder->setTextInteractionFlags(Qt::TextSelectableByMouse);
	lay->addWidget(m_folder);

	m_strip = new frame_strip(this);
	lay->addWidget(m_strip);

	QHBoxLayout *row = new QHBoxLayout;
	QPushButton *prev = new QPushButton("<", this);
	QPushButton *next = new QPushButton(">", this);
	prev->setMaximumWidth(32);
	next->setMaximumWidth(32);
	m_play = new QPushButton("play", this);
	m_play->setCheckable(true);
	m_spin = new QSpinBox(this);
	m_spin->setPrefix("file ");
	m_spin->setMinimum(1);
	QPushButton *set_first = new QPushButton("first = this file", this);
	QPushButton *set_last = new QPushButton("last = this file", this);
	set_first->setToolTip("images_interval: the run starts at the file shown");
	set_last->setToolTip("images_interval: the run ends at the file shown");
	m_interval = new QLabel(this);
	row->addWidget(m_play);
	row->addWidget(prev);
	row->addWidget(next);
	row->addWidget(m_spin);
	row->addSpacing(12);
	row->addWidget(set_first);
	row->addWidget(set_last);
	row->addSpacing(12);
	row->addWidget(m_interval, 1);
	m_fetch = new QPushButton("Fetch this frame", this);
	m_fetch->setToolTip("copy the image shown from the remote computer (ssh) into the local cache and show it");
	m_fetch_auto = new QCheckBox("fetch on each change", this);
	m_fetch_auto->setToolTip("copy every frame shown from the remote computer (one ssh call per frame)");
	m_fetch->hide();
	m_fetch_auto->hide();
	row->addWidget(m_fetch);
	row->addWidget(m_fetch_auto);
	lay->addLayout(row);
	connect(m_fetch, &QPushButton::clicked, this, [this]() { fetch_current(); });

	m_fig = new qtfigure::figure("image", 0, this);
	m_fig->get_axes().xlabel = "x (pixel)";
	m_fig->get_axes().ylabel = "y (pixel)";
	lay->addWidget(m_fig, 1);

	m_info = new QLabel(this);
	m_info->setWordWrap(true);
	m_info->setTextInteractionFlags(Qt::TextSelectableByMouse);
	lay->addWidget(m_info);

	m_timer = new QTimer(this);
	m_timer->setInterval(100);
	connect(m_timer, &QTimer::timeout, this, [this]() {
		if (m_files.isEmpty()) return;
		show_file((current() + 1) % m_files.size());
	});
	connect(m_play, &QPushButton::toggled, this, [this](bool on) { if (on) m_timer->start(); else m_timer->stop(); });
	connect(prev, &QPushButton::clicked, this, [this]() { show_file(current() - 1); });
	connect(next, &QPushButton::clicked, this, [this]() { show_file(current() + 1); });
	connect(m_spin, QOverload<int>::of(&QSpinBox::valueChanged), this, [this](int v) { if (v - 1 != current()) show_file(v - 1); });
	connect(m_strip, &frame_strip::current_changed, this, [this](int k) { show_file(k); });
	connect(m_strip, &frame_strip::interval_edited, this, [this](int f, int l) {
		m_first = f;
		m_last = l;
		update_labels();
		emit interval_edited(f, l);
	});
	connect(set_first, &QPushButton::clicked, this, [this]() {
		const int k = current() + 1;
		const int last = (m_last > 0) ? m_last : m_files.size();
		if (k >= last) return;
		set_interval(k, last);
		emit interval_edited(m_first, m_last);
	});
	connect(set_last, &QPushButton::clicked, this, [this]() {
		const int k = current() + 1;
		const int first = (m_first > 0) ? m_first : 1;
		if (k <= first) return;
		set_interval(first, k);
		emit interval_edited(m_first, m_last);
	});
	set_files(QStringList(), QVector<bool>(), 0, 0, "no configuration");
}

void image_browser::set_files(const QStringList &files, const QVector<bool> &valid, int first, int last, const QString &folder_text)
{
	const bool same = (files == m_files);
	m_files = files;
	m_valid = (valid.size() == files.size()) ? valid : QVector<bool>();
	m_folder->setText(folder_text);
	m_strip->set_files(files.size(), m_valid);
	m_spin->blockSignals(true);
	m_spin->setMaximum(std::max(1, (int)(files.size())));
	m_spin->blockSignals(false);
	set_interval(first, last);
	if (files.isEmpty())
	{
		m_values.clear();
		m_image = image_data();
		m_fig->unbind();
		m_fig->refresh();
		m_info->setText("");
		return;
	}
	// a new list: the first file of images_interval
	if (!same || m_values.empty()) show_file(same ? current() : std::max(0, std::min((int)(files.size()) - 1, first - 1)));
	else update_labels();
}

void image_browser::set_interval(int first, int last)
{
	m_first = first;
	m_last = last;
	const int n = m_files.size();
	// 0 = first / last file; the last is clamped as diffmicro does
	int f = (first == 0) ? 1 : first;
	int l = (last == 0 || last > n) ? n : last;
	m_strip->set_interval(n > 0 ? f : 0, n > 0 ? l : 0);
	update_labels();
}

int image_browser::current() const
{
	return m_strip->current();
}

void image_browser::show_file(int k)
{
	if (m_files.isEmpty()) return;
	k = std::max(0, std::min((int)(m_files.size()) - 1, k));
	m_strip->blockSignals(true);
	m_strip->set_current(k);
	m_strip->blockSignals(false);
	m_spin->blockSignals(true);
	m_spin->setValue(k + 1);
	m_spin->blockSignals(false);
	m_error.clear();
	if (remote())
	{
		const QString local = cached_path(m_files[k]);
		if (QFileInfo::exists(local)) show_image(local);
		else if (m_fetch_auto->isChecked()) fetch_current();
		else
		{
			m_error = "remote image on " + m_remote_label + ", not copied yet: \"Fetch this frame\" copies it (" + m_files[k] + ")";
			m_values.clear();
			m_fig->unbind();
			m_fig->refresh();
			update_labels();
		}
		return;
	}
	show_image(m_files[k]);
}

void image_browser::show_image(const QString &file)
{
	m_error.clear();
	if (!read_image_file(file, m_image, m_error))
	{
		m_values.clear();
		m_fig->unbind();
		m_fig->refresh();
	}
	else
	{
		m_values.assign(m_image.pixels.begin(), m_image.pixels.end());
		const bool size_changed = (m_fig->dimx() != m_image.dimx) || (m_fig->dimy() != m_image.dimy);
		m_fig->bind(m_image.dimx, m_image.dimy, m_values.data());
		m_fig->refresh();
		if (size_changed || m_first_show) m_fig->reset_view();
		// the contrast panel is part of the preview (qtfigure opens it at the first bind only if the figure is visible)
		if (m_first_show) m_fig->show_side_panel(true);
		m_first_show = false;
	}
	update_labels();
}

void image_browser::set_remote(fetch_function fetch, const QString &cache_dir, const QString &label)
{
	m_fetch_fn = fetch;
	m_cache_dir = cache_dir;
	m_remote_label = label;
	m_fetch->setVisible(remote());
	m_fetch_auto->setVisible(remote());
	m_values.clear();
	m_files.clear();
}

void image_browser::set_fetch_on_change(bool on) { m_fetch_auto->setChecked(on); }

QString image_browser::cached_path(const QString &remote_file) const
{
	const int slash = remote_file.lastIndexOf('/');
	const QString dir = (slash >= 0) ? remote_file.left(slash) : QString();
	const QString name = (slash >= 0) ? remote_file.mid(slash + 1) : remote_file;
	const QString key = QString::fromLatin1(QCryptographicHash::hash((m_remote_label + "\n" + dir).toUtf8(), QCryptographicHash::Md5).toHex().left(16));
	return QDir(m_cache_dir).filePath(key + "/" + name);
}

bool image_browser::fetch_current()
{
	if (!remote() || m_files.isEmpty()) return false;
	const int k = current();
	const QString local = cached_path(m_files[k]);
	QString err;
	m_fetch->setEnabled(false);
	m_fetch->setText("fetching ...");
	const bool ok = m_fetch_fn(m_files[k], local, err);
	m_fetch->setText("Fetch this frame");
	m_fetch->setEnabled(true);
	if (!ok)
	{
		m_error = "cannot copy " + m_files[k] + " from " + m_remote_label + ": " + err;
		update_labels();
		return false;
	}
	if (current() == k) show_image(local);
	return true;
}

QString image_browser::info_text() const
{
	if (m_files.isEmpty()) return "";
	const int k = current();
	QString t = QString("file %1 of %2 : %3").arg(k + 1).arg(m_files.size()).arg(QFileInfo(m_files[k]).fileName());
	// flags of the file (also for a remote frame not copied yet, or an unreadable file)
	QString flags;
	if (!m_valid.isEmpty()) flags += m_valid[k] ? "   |   valid (1)" : "   |   INVALID (0 in the valid-image file)";
	const int n = m_files.size();
	const int f = (m_first == 0) ? 1 : m_first, l = (m_last == 0 || m_last > n) ? n : m_last;
	if (k + 1 < f || k + 1 > l) flags += "   |   outside images_interval";
	if (!m_error.isEmpty()) return t + flags + "\n" + m_error;
	double mn = 0, mx = 0, sum = 0;
	if (!m_image.pixels.empty())
	{
		mn = mx = m_image.pixels[0];
		for (std::uint16_t v : m_image.pixels) { mn = std::min(mn, (double)(v)); mx = std::max(mx, (double)(v)); sum += v; }
	}
	t += QString("   |   %1 x %2 pixels, %3 bit (%4)").arg(m_image.dimx).arg(m_image.dimy).arg(m_image.bits).arg(m_image.format);
	t += QString("   |   min %1, max %2, mean %3").arg(mn).arg(mx).arg(sum / std::max<size_t>(1, m_image.pixels.size()), 0, 'g', 8);
	return t + flags;
}

void image_browser::update_labels()
{
	const int n = m_files.size();
	if (n == 0)
	{
		m_interval->setText("");
		m_info->setText("");
		return;
	}
	const int f = (m_first == 0) ? 1 : m_first, l = (m_last == 0 || m_last > n) ? n : m_last;
	QString it = QString("images_interval %1 %2").arg(m_first).arg(m_last);
	if (l > f) it += QString("  ->  files %1 .. %2 (%3 images)").arg(f).arg(l).arg(l - f + 1);
	if (!m_valid.isEmpty())
	{
		const int bad = (int)(std::count(m_valid.begin(), m_valid.end(), false));
		it += QString(", %1 flagged invalid in the folder").arg(bad);
	}
	m_interval->setText(it);
	m_info->setText(info_text());
}

} // namespace dmgui
