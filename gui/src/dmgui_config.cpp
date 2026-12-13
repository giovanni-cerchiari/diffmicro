/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_config.h"
#include "dmgui_images.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpressionValidator>
#include <QScrollArea>
#include <QSplitter>
#include <QTextDocument>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace dmgui {

namespace {

QString qs(const std::string &s) { return QString::fromStdString(s); }
std::string ss(const QString &s) { return s.toStdString(); }

/*!runs f with the current directory set to dir (relative paths of user.txt are resolved from there)*/
template <class F>
auto in_folder(const QString &dir, F f) -> decltype(f())
{
	const QString old = QDir::currentPath();
	const bool change = !dir.isEmpty() && dir != old;
	if (change) QDir::setCurrent(dir);
	auto r = f();
	if (change) QDir::setCurrent(old);
	return r;
}

QString size_text(double bytes)
{
	const char *u[] = { "bytes", "KiB", "MiB", "GiB", "TiB" };
	int k = 0;
	while (bytes >= 1024.0 && k < 4) { bytes /= 1024.0; ++k; }
	return QString::number(bytes, 'g', (k == 0) ? 10 : 3) + " " + u[k];
}

const char *ERROR_STYLE = "color: #b00020;";
const char *WARNING_STYLE = "color: #9a5800;";
const char *NOTE_STYLE = "color: palette(mid); font-style: italic;";

} // namespace

//============================================================================================================
// config_model

config_model::config_model(QObject *parent) : QObject(parent)
{
	new_document();
}

void config_model::new_document()
{
	const bool was = dirty();
	dmf::user_config c;
	c.start = true;
	m_doc = dmf::config_document::from_config(c, "untitled");
	m_saved = m_doc.to_string();
	m_path.clear();
	emit path_changed(m_path);
	emit_changes("", was);
}

bool config_model::open(const QString &path, QString &error)
{
	const QString abs = QFileInfo(path).absoluteFilePath();
	dmf::config_document doc;
	std::vector<dmf::message> msgs;
	if (!doc.read_file(ss(abs), msgs))
	{
		error = msgs.empty() ? ("cannot read " + abs) : qs(dmf::message_text(msgs.front()));
		return false;
	}
	const bool was = dirty();
	m_doc = doc;
	m_saved = m_doc.to_string();
	m_path = abs;
	emit path_changed(m_path);
	emit_changes("", was);
	return true;
}

bool config_model::save(QString &error)
{
	if (m_path.isEmpty()) { error = "no file name"; return false; }
	return save_as(m_path, error);
}

bool config_model::save_as(const QString &path, QString &error)
{
	const QString abs = QFileInfo(path).absoluteFilePath();
	if (!m_doc.write_file(ss(abs)))
	{
		error = "cannot write " + abs;
		return false;
	}
	const bool was = dirty();
	const bool renamed = (abs != m_path);
	m_path = abs;
	m_doc.set_name(ss(abs));
	m_saved = m_doc.to_string();
	if (renamed) emit path_changed(m_path);
	// the messages name the file: validate again
	emit_changes(renamed ? QString() : QString("#saved"), was);
	return true;
}

bool config_model::write_copy(const QString &path, QString &error) const
{
	if (!m_doc.write_file(ss(path)))
	{
		error = "cannot write " + path;
		return false;
	}
	return true;
}

bool config_model::dirty() const
{
	return m_doc.to_string() != m_saved;
}

QString config_model::display_name() const
{
	return m_path.isEmpty() ? QString("untitled") : QFileInfo(m_path).fileName();
}

QString config_model::value(const QString &field) const
{
	return qs(m_doc.get(ss(field)));
}

bool config_model::has(const QString &field) const
{
	return m_doc.has(ss(field));
}

void config_model::set_value(const QString &field, const QString &text)
{
	if (m_doc.has(ss(field)) && qs(m_doc.get(ss(field))) == text.trimmed()) return;
	const bool was = dirty();
	m_doc.set(ss(field), ss(text.trimmed()));
	emit_changes(field, was);
}

void config_model::remove_field(const QString &field)
{
	if (!m_doc.has(ss(field))) return;
	const bool was = dirty();
	m_doc.remove(ss(field));
	emit_changes(field, was);
}

void config_model::emit_changes(const QString &field, bool was_dirty)
{
	emit changed(field);
	if (was_dirty != dirty()) emit dirty_changed(dirty());
}

QString config_model::base_folder() const
{
	return m_path.isEmpty() ? QDir::currentPath() : QFileInfo(m_path).absolutePath();
}

void config_model::set_remote(const QString &label)
{
	if (label == m_remote_label) return;
	m_remote_label = label;
	m_remote_files_path.clear();
	m_remote_files.clear();
	m_remote_files_known = false;
	m_remote_valid_path.clear();
	m_remote_valid_text.clear();
	m_remote_valid_known = false;
	emit changed("#saved");   // validate again
}

void config_model::set_remote_valid_text(const QString &path, const QByteArray &text, bool known)
{
	m_remote_valid_path = known ? path : QString();
	m_remote_valid_text = known ? text.toStdString() : std::string();
	m_remote_valid_known = known;
	emit changed("#saved");
}

void config_model::set_remote_files(const QString &path_images, const QStringList &files, bool known)
{
	m_remote_files_path = known ? path_images : QString();
	m_remote_files.clear();
	for (const QString &f : files) m_remote_files.push_back(ss(f));
	m_remote_files_known = known;
	emit changed("#saved");
}

dmf::validation_result config_model::validate() const
{
	if (remote())
	{
		// paths of the other computer: text only (diffmicro --check there is the reference)
		std::vector<dmf::message> msgs;
		dmf::field_map fields = dmf::parse_fields(m_doc, msgs);
		dmf::validate_options o;
		o.check_files = false;
		o.separator = '/';
		const bool known = m_remote_files_known && m_remote_files_path == value("path_images");
		o.folder_files = known ? &m_remote_files : nullptr;
		o.valid_images_text = remote_valid_known() ? &m_remote_valid_text : nullptr;
		dmf::validation_result r = dmf::validate_config(fields, dmf::user_config(), o);
		r.messages.insert(r.messages.begin(), msgs.begin(), msgs.end());
		return r;
	}
	return in_folder(base_folder(), [this]() {
		std::vector<dmf::message> msgs;
		dmf::field_map fields = dmf::parse_fields(m_doc, msgs);
		dmf::validation_result r = dmf::validate_config(fields, dmf::user_config());
		r.messages.insert(r.messages.begin(), msgs.begin(), msgs.end());
		return r;
	});
}

//============================================================================================================
// help texts

QString field_help(const QString &f)
{
	static const QMap<QString, QString> h = {
		{ "path_images", "Folder of the images (required). Image files: .tif, .tiff and .png (any case; 8 or 16-bit unsigned grayscale, "
		                 "all of the size and depth of the first one; no JPEG), sorted by the last number in the name. Its last component "
		                 "names the output files." },
		{ "images_interval", "First and last image file (positions 1..number of files; 0 = first / last file). At least two images." },
		{ "flg_file_valid_image", "1: use the valid-image file (file_valid_images is then required)." },
		{ "file_valid_images", "Text file with one line 0 or 1 per image file of path_images (0 = invalid image). Read whenever "
		                       "this field is given. Time correlation cannot skip images: with this file the run uses FIFO." },
		{ "number_of_averages", "Maximum number of image pairs averaged per lag (0 = all). Time correlation always averages all pairs." },
		{ "delay_max", "Largest lag, in images (0 = all). Time correlation computes every lag 0 .. N-1." },
		{ "frequency_max", "Maximum frequency kept for each power spectrum (required, >= 1)." },
		{ "path_output", "Existing folder for the output files (required)." },
		{ "flg_write_images_average", "1: write <name>_average.vet (image DC terms, proportional to the image means)." },
		{ "flg_write_power_spectra", "1: write one <name>_spectrum_<lag>.mat per lag (large)." },
		{ "flg_write_azimuthal_averages", "1: write <name>_dinamics.mat (azimuthal averages, square images only)." },
		{ "EXECUTION_MODE", "1: FIFO; 0: time correlation." },
		{ "HARDWARE_SELECTION", "1: CPU; 0: GPU (CUDA)." },
		{ "NUMBER_THREAD_GPU", "Threads per block on the GPU (>= 1)." },
		{ "NUMBER_THREAD_CPU", "CPU threads (also the image decoding threads) (>= 1)." },
		{ "RAM_CPU", "Memory in bytes for the CPU paths (>= 1)." },
		{ "GRAPH_MODE", "Legacy field (graph windows of earlier versions of diffmicro). 1: a run in this program (live views) "
		                "brings the Live page to the front when it starts. The graphs are shown live for every run in this "
		                "program, whatever this field; the diffmicro program and separate / remote runs show no graphs "
		                "(GRAPH_MODE 1: a warning in the log, the run proceeds)." },
		{ "start", "Legacy field (configuration window of earlier versions). 0: \"diffmicro user.txt\" refuses to run the file "
		           "(exit code 1, it points to diffmicro-gui). Runs started from this GUI always run (--set start=1); "
		           "write 1 for runs started by hand." },
	};
	return h.value(f);
}

//============================================================================================================
// config_form

config_form::config_form(config_model *model, QWidget *parent) : QWidget(parent), m_model(model)
{
	QVBoxLayout *top = new QVBoxLayout(this);
	top->setContentsMargins(4, 4, 4, 4);
	m_remote_banner = new QLabel(this);
	m_remote_banner->setWordWrap(true);
	m_remote_banner->setStyleSheet("background: #fff4d6; color: #5a3d00; border: 1px solid #d9b44a; padding: 5px;");
	m_remote_banner->hide();
	top->addWidget(m_remote_banner);
	QSplitter *split = new QSplitter(Qt::Horizontal, this);
	top->addWidget(split, 1);

	// ---- left: the fields, grouped
	QScrollArea *scroll = new QScrollArea(split);
	scroll->setWidgetResizable(true);
	QWidget *left = new QWidget;
	QVBoxLayout *lv = new QVBoxLayout(left);
	auto group = [&](const QString &title) {
		QGroupBox *g = new QGroupBox(title, left);
		QFormLayout *f = new QFormLayout(g);
		f->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
		f->setLabelAlignment(Qt::AlignRight | Qt::AlignTop);
		lv->addWidget(g);
		return f;
	};
	QFormLayout *g_in = group("Input");
	add_line_field(g_in, "path_images", "path_images", "folder of the images (required)", false, 1);
	add_flag_field(g_in, "flg_file_valid_image", "flg_file_valid_image", "use the valid-image file");
	add_line_field(g_in, "file_valid_images", "file_valid_images", "text file: one 0/1 line per image file", false, 2);
	QFormLayout *g_range = group("Range");
	add_interval_field(g_range);
	add_line_field(g_range, "number_of_averages", "number_of_averages", "", true, 0);
	add_line_field(g_range, "delay_max", "delay_max", "", true, 0);
	QFormLayout *g_an = group("Analysis");
	add_choice_field(g_an, "EXECUTION_MODE", "EXECUTION_MODE", "FIFO (1)", "time correlation (0)");
	add_line_field(g_an, "frequency_max", "frequency_max", "required, >= 1", true, 0);
	QFormLayout *g_out = group("Output");
	add_line_field(g_out, "path_output", "path_output", "existing folder (required)", false, 1);
	add_flag_field(g_out, "flg_write_images_average", "flg_write_images_average", "image means: <name>_average.vet");
	add_flag_field(g_out, "flg_write_power_spectra", "flg_write_power_spectra", "spectra: <name>_spectrum_<lag>.mat");
	add_flag_field(g_out, "flg_write_azimuthal_averages", "flg_write_azimuthal_averages", "azimuthal averages: <name>_dinamics.mat");
	QFormLayout *g_hw = group("Hardware");
	add_choice_field(g_hw, "HARDWARE_SELECTION", "HARDWARE_SELECTION", "CPU (1)", "GPU (0)");
	add_line_field(g_hw, "NUMBER_THREAD_GPU", "NUMBER_THREAD_GPU", "", true, 0);
	add_line_field(g_hw, "NUMBER_THREAD_CPU", "NUMBER_THREAD_CPU", "", true, 0);
	add_line_field(g_hw, "RAM_CPU", "RAM_CPU", "", true, 0);
	QFormLayout *g_old = group("Legacy fields (windows of earlier versions)");
	add_flag_field(g_old, "GRAPH_MODE", "GRAPH_MODE", "show the Live page when a run in this program starts");
	add_flag_field(g_old, "start", "start", "run at once (0: diffmicro refuses the file, earlier the configuration window)");
	lv->addStretch(1);
	scroll->setWidget(left);

	// ---- right: summary, derived values, messages, other lines of the file
	QWidget *right = new QWidget(split);
	QVBoxLayout *rv = new QVBoxLayout(right);
	m_summary = new QLabel(right);
	m_summary->setWordWrap(true);
	QFont bf = m_summary->font();
	bf.setBold(true);
	m_summary->setFont(bf);
	rv->addWidget(m_summary);
	QGroupBox *gd = new QGroupBox("Derived values (as the run will use them)", right);
	QVBoxLayout *gdl = new QVBoxLayout(gd);
	m_derived = new QLabel(gd);
	m_derived->setWordWrap(true);
	m_derived->setTextFormat(Qt::RichText);
	m_derived->setTextInteractionFlags(Qt::TextSelectableByMouse);
	m_derived->setAlignment(Qt::AlignTop | Qt::AlignLeft);
	gdl->addWidget(m_derived);
	rv->addWidget(gd, 2);
	QGroupBox *gm = new QGroupBox("Messages (as diffmicro --check prints them)", right);
	QVBoxLayout *gml = new QVBoxLayout(gm);
	m_messages = new QListWidget(gm);
	m_messages->setWordWrap(true);
	gml->addWidget(m_messages);
	rv->addWidget(gm, 1);
	QGroupBox *go = new QGroupBox("Other lines of the file (comments, unknown fields: kept when saving)", right);
	QVBoxLayout *gol = new QVBoxLayout(go);
	m_other = new QPlainTextEdit(go);
	m_other->setReadOnly(true);
	m_other->setMaximumHeight(110);
	gol->addWidget(m_other);
	rv->addWidget(go);
	split->addWidget(scroll);
	split->addWidget(right);
	split->setStretchFactor(0, 3);
	split->setStretchFactor(1, 2);

	connect(m_messages, &QListWidget::itemActivated, this, [this](QListWidgetItem *it) {
		const QString f = it->data(Qt::UserRole).toString();
		if (QWidget *w = editor(f)) w->setFocus();
	});

	m_timer = new QTimer(this);
	m_timer->setSingleShot(true);
	m_timer->setInterval(250);
	connect(m_timer, &QTimer::timeout, this, [this]() { validate_now(); });
	connect(m_model, &config_model::changed, this, [this](const QString &field) {
		if (field.isEmpty()) { reload(); validate_now(); }
		else if (field == "#saved") validate_now();
		else
		{
			if (!m_loading)
			{
				// an edit made elsewhere (image browser): show it
				auto it = m_fields.find(field);
				if (it != m_fields.end() && it->load && !(it->editor && it->editor->hasFocus())) { m_loading = true; it->load(); m_loading = false; }
			}
			m_timer->start();
		}
	});
	reload();
	validate_now();
}

void config_form::add_row(QFormLayout *form, field_ui &f, const QString &label, QWidget *editor_row)
{
	QWidget *box = new QWidget;
	QVBoxLayout *v = new QVBoxLayout(box);
	v->setContentsMargins(0, 0, 0, 0);
	v->setSpacing(1);
	v->addWidget(editor_row);
	f.note = new QLabel(box);
	f.note->setWordWrap(true);
	f.note->setStyleSheet(NOTE_STYLE);
	f.note->hide();
	v->addWidget(f.note);
	f.message = new QLabel(box);
	f.message->setWordWrap(true);
	f.message->setTextInteractionFlags(Qt::TextSelectableByMouse);
	f.message->hide();
	v->addWidget(f.message);
	f.label = new QLabel(label);
	f.label->setToolTip(field_help(f.name));
	editor_row->setToolTip(field_help(f.name));
	form->addRow(f.label, box);
}

void config_form::add_line_field(QFormLayout *form, const QString &name, const QString &label, const QString &placeholder,
	bool whole_number, int browse)
{
	field_ui f;
	f.name = name;
	QWidget *row = new QWidget;
	QHBoxLayout *h = new QHBoxLayout(row);
	h->setContentsMargins(0, 0, 0, 0);
	QLineEdit *e = new QLineEdit(row);
	e->setObjectName(name);
	const std::map<std::string, std::string> defaults = dmf::config_to_text(dmf::user_config());
	QString ph = placeholder;
	if (whole_number)
	{
		// digits only (an optional '+'): the limits are checked by the validation, which names them
		e->setValidator(new QRegularExpressionValidator(QRegularExpression("\\+?[0-9]{0,19}"), e));
		if (ph.isEmpty()) ph = "absent: default " + qs(defaults.at(ss(name)));
	}
	e->setPlaceholderText(ph);
	h->addWidget(e, 1);
	if (browse)
	{
		QPushButton *b = new QPushButton("...", row);
		b->setMaximumWidth(34);
		b->setToolTip(browse == 1 ? "choose a folder" : "choose a file");
		h->addWidget(b);
		m_browse_buttons << b;
		connect(b, &QPushButton::clicked, this, [this, e, name, browse]() {
			QString start = e->text().isEmpty() ? m_model->base_folder() : QDir(m_model->base_folder()).absoluteFilePath(e->text());
			QString p = (browse == 1) ? QFileDialog::getExistingDirectory(this, name, start)
			                          : QFileDialog::getOpenFileName(this, name, start);
			if (p.isEmpty()) return;
			// diffmicro appends the separator itself; keep the user's habit of a final one for folders
			if (browse == 1 && !p.endsWith('/')) p += '/';
			e->setText(QDir::toNativeSeparators(p));
			m_model->set_value(name, e->text());
		});
	}
	connect(e, &QLineEdit::textEdited, this, [this, name](const QString &t) {
		m_loading = true;
		if (t.isEmpty() && name != "path_images" && name != "path_output" && name != "frequency_max") m_model->remove_field(name);
		else m_model->set_value(name, t);
		m_loading = false;
	});
	f.editor = e;
	f.load = [this, e, name]() {
		const QString v = m_model->has(name) ? m_model->value(name) : QString();
		if (e->text() != v) e->setText(v);
	};
	add_row(form, f, label, row);
	m_fields.insert(name, f);
}

void config_form::add_flag_field(QFormLayout *form, const QString &name, const QString &label, const QString &text)
{
	field_ui f;
	f.name = name;
	QCheckBox *c = new QCheckBox(text);
	c->setObjectName(name);
	connect(c, &QCheckBox::clicked, this, [this, name](bool on) {
		m_loading = true;
		m_model->set_value(name, on ? "1" : "0");
		m_loading = false;
	});
	f.editor = c;
	f.load = [this, c, name]() {
		const std::map<std::string, std::string> defaults = dmf::config_to_text(dmf::user_config());
		const QString v = m_model->has(name) ? m_model->value(name) : qs(defaults.at(ss(name)));
		c->setChecked(v == "1");
	};
	add_row(form, f, label, c);
	m_fields.insert(name, f);
}

void config_form::add_choice_field(QFormLayout *form, const QString &name, const QString &label, const QString &text1, const QString &text0)
{
	field_ui f;
	f.name = name;
	QComboBox *c = new QComboBox;
	c->setObjectName(name);
	c->addItem(text1, "1");
	c->addItem(text0, "0");
	connect(c, QOverload<int>::of(&QComboBox::activated), this, [this, c, name](int k) {
		m_loading = true;
		m_model->set_value(name, c->itemData(k).toString());
		m_loading = false;
	});
	f.editor = c;
	f.load = [this, c, name]() {
		const std::map<std::string, std::string> defaults = dmf::config_to_text(dmf::user_config());
		const QString v = m_model->has(name) ? m_model->value(name) : qs(defaults.at(ss(name)));
		// an invalid value (not 0 / 1) shows no choice; the message says why
		c->setCurrentIndex(c->findData(v));
	};
	add_row(form, f, label, c);
	m_fields.insert(name, f);
}

void config_form::add_interval_field(QFormLayout *form)
{
	field_ui f;
	f.name = "images_interval";
	QWidget *row = new QWidget;
	QHBoxLayout *h = new QHBoxLayout(row);
	h->setContentsMargins(0, 0, 0, 0);
	for (int k = 0; k < 2; ++k)
	{
		m_interval[k] = new QLineEdit(row);
		m_interval[k]->setObjectName(k == 0 ? "images_interval_first" : "images_interval_last");
		m_interval[k]->setValidator(new QRegularExpressionValidator(QRegularExpression("\\+?[0-9]{0,19}"), m_interval[k]));
		m_interval[k]->setPlaceholderText(k == 0 ? "first (0 = first file)" : "last (0 = last file)");
		h->addWidget(new QLabel(k == 0 ? "first" : "last", row));
		h->addWidget(m_interval[k], 1);
		connect(m_interval[k], &QLineEdit::textEdited, this, [this]() {
			m_loading = true;
			const QString a = m_interval[0]->text().trimmed(), b = m_interval[1]->text().trimmed();
			if (a.isEmpty() && b.isEmpty()) m_model->remove_field("images_interval");
			else m_model->set_value("images_interval", a + "\t" + b);
			m_loading = false;
		});
	}
	f.editor = row;
	f.load = [this]() {
		QString a, b;
		if (m_model->has("images_interval"))
		{
			const QStringList v = m_model->value("images_interval").split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
			if (v.size() == 2) { a = v[0]; b = v[1]; }
			else a = m_model->value("images_interval");
		}
		if (m_interval[0]->text() != a) m_interval[0]->setText(a);
		if (m_interval[1]->text() != b) m_interval[1]->setText(b);
	};
	add_row(form, f, "images_interval", row);
	m_fields.insert(f.name, f);
}

QString config_form::remote_banner_text() const
{
	if (!m_model->remote()) return QString();
	return "Remote paths on " + m_model->remote_label() + ": path_images, path_output and file_valid_images are paths of that "
		"computer (relative ones: from the remote work folder). Here they are checked as text only, the image files are "
		"listed over ssh; \"Check with diffmicro\" (Run page) runs diffmicro --check there.";
}

void config_form::update_remote_mode()
{
	const bool remote = m_model->remote();
	m_remote_banner->setText(remote_banner_text());
	m_remote_banner->setVisible(remote);
	for (QPushButton *b : m_browse_buttons)
	{
		b->setEnabled(!remote);
		b->setToolTip(remote ? QString("remote paths: type the path of the other computer") : QString("choose a folder or file on this computer"));
	}
	validate_now();
}

void config_form::reload()
{
	m_loading = true;
	for (field_ui &f : m_fields) if (f.load) f.load();
	m_loading = false;
	// lines that are not known fields
	QStringList other;
	const std::vector<std::string> &lines = m_model->document().lines();
	for (size_t k = 0; k < lines.size(); ++k)
	{
		const std::string name = dmf::line_field_name(lines[k]);
		if (!name.empty() && dmf::is_config_field(name)) continue;
		QString l = qs(lines[k]);
		if (l.endsWith('\r')) l.chop(1);
		if (l.trimmed().isEmpty()) continue;
		other << QString("%1: %2").arg(k + 1, 3).arg(l);
	}
	m_other->setPlainText(other.isEmpty() ? QString("(none)") : other.join("\n"));
}

QWidget *config_form::editor(const QString &field) const
{
	auto it = m_fields.find(field);
	return it == m_fields.end() ? nullptr : it->editor;
}

QLineEdit *config_form::line_edit(const QString &field) const { return qobject_cast<QLineEdit *>(editor(field)); }
QCheckBox *config_form::check_box(const QString &field) const { return qobject_cast<QCheckBox *>(editor(field)); }
QComboBox *config_form::combo_box(const QString &field) const { return qobject_cast<QComboBox *>(editor(field)); }

QString config_form::field_message(const QString &field) const
{
	auto it = m_fields.find(field);
	return (it == m_fields.end() || it->message->isHidden()) ? QString() : it->message->text();
}

QString config_form::field_note(const QString &field) const
{
	auto it = m_fields.find(field);
	return (it == m_fields.end() || it->note->isHidden()) ? QString() : it->note->text();
}

QStringList config_form::messages() const
{
	QStringList l;
	for (int k = 0; k < m_messages->count(); ++k)
		if (m_messages->item(k)->data(Qt::UserRole + 1).toBool()) l << m_messages->item(k)->text();
	return l;
}

QString config_form::derived_text() const
{
	QTextDocument d;
	d.setHtml(m_derived->text());
	return d.toPlainText();
}

QString config_form::other_lines_text() const
{
	return m_other->toPlainText();
}

bool config_form::flag_value(const QString &field, bool def) const
{
	if (!m_model->has(field)) return def;
	const QString v = m_model->value(field);
	if (v == "1") return true;
	if (v == "0") return false;
	return def;
}

void config_form::set_note(const QString &field, const QString &text)
{
	auto it = m_fields.find(field);
	if (it == m_fields.end()) return;
	it->note->setText(text);
	it->note->setVisible(!text.isEmpty());
}

void config_form::validate_now()
{
	m_timer->stop();
	m_result = m_model->validate();
	const dmf::validation_result &r = m_result;

	// messages: the list (all, in order) and next to the fields
	QMap<QString, QStringList> by_field;
	QMap<QString, bool> field_error;
	m_messages->clear();
	for (const dmf::message &m : r.messages)
	{
		const QString text = qs(dmf::message_text(m));
		QListWidgetItem *it = new QListWidgetItem(text, m_messages);
		it->setData(Qt::UserRole, qs(m.field));
		it->setData(Qt::UserRole + 1, true);
		it->setForeground(m.level == dmf::severity::error ? QColor(0xb0, 0x00, 0x20) : QColor(0x9a, 0x58, 0x00));
		QString tip = m.field.empty() ? QString() : ("field " + qs(m.field));
		if (m.line > 0) tip += QString(", line %1").arg(m.line);
		it->setToolTip(tip);
		if (!m.field.empty())
		{
			by_field[qs(m.field)] << text;
			if (m.level == dmf::severity::error) field_error[qs(m.field)] = true;
		}
	}
	if (r.messages.empty())
	{
		QListWidgetItem *it = new QListWidgetItem("no message", m_messages);
		it->setData(Qt::UserRole + 1, false);
		it->setForeground(QColor(0x40, 0x80, 0x40));
	}
	for (field_ui &f : m_fields)
	{
		auto it = by_field.find(f.name);
		if (it == by_field.end()) { f.message->hide(); f.message->clear(); continue; }
		f.message->setText(it->join("\n"));
		f.message->setStyleSheet(field_error.value(f.name) ? ERROR_STYLE : WARNING_STYLE);
		f.message->show();
	}
	const int n_err = (int)(std::count_if(r.messages.begin(), r.messages.end(), [](const dmf::message &m) { return m.level == dmf::severity::error; }));
	const int n_warn = (int)(r.messages.size()) - n_err;
	if (r.ok)
	{
		m_summary->setText((n_warn ? QString("Configuration valid, %1 warning(s)").arg(n_warn) : QString("Configuration valid")) +
			(m_model->remote() ? QString(" (remote paths: checked as text here)") : QString()));
		m_summary->setStyleSheet(n_warn ? WARNING_STYLE : "color: #207020;");
	}
	else
	{
		m_summary->setText(QString("Configuration invalid: %1 error(s)%2 - diffmicro would not run")
			.arg(n_err).arg(n_warn ? QString(", %1 warning(s)").arg(n_warn) : QString()));
		m_summary->setStyleSheet(ERROR_STYLE);
	}
	update_notes(r);
	update_derived(r);
	emit validated(r);
}

void config_form::update_notes(const dmf::validation_result &r)
{
	const dmf::user_config def;
	const bool fifo = flag_value("EXECUTION_MODE", def.execution_mode_fifo);
	const bool cpu = flag_value("HARDWARE_SELECTION", def.hardware_cpu);
	const QString n_img = (r.ok && !r.image_files.empty()) ? QString::number(r.image_files.size()) : QString("N");

	// hardware-dependent fields
	if (QWidget *w = editor("RAM_CPU")) w->setEnabled(cpu);
	if (QWidget *w = editor("NUMBER_THREAD_GPU")) w->setEnabled(!cpu);
	QString ram;
	if (m_model->has("RAM_CPU"))
	{
		bool ok = false;
		const double b = m_model->value("RAM_CPU").toDouble(&ok);
		if (ok) ram = "= " + size_text(b);
	}
	if (!cpu) ram += QString(ram.isEmpty() ? "" : "; ") + "used by the CPU paths only (GPU selected)";
	set_note("RAM_CPU", ram);
	set_note("NUMBER_THREAD_GPU", cpu ? "used by the GPU paths only (CPU selected)" : QString());

	// mode-dependent remarks
	if (!fifo)
	{
		set_note("number_of_averages", "time correlation: all the image pairs of each lag are averaged (" + n_img +
			"); another value is replaced (warning)");
		set_note("delay_max", "ignored in time correlation: every lag 0 .. " + ((r.ok && !r.image_files.empty()) ? QString::number(r.image_files.size() - 1) : QString("N-1")) + " is computed");
	}
	else
	{
		const bool eff = r.ok && !r.image_files.empty();
		set_note("number_of_averages", eff ? QString("effective: %1 (0 = all)").arg(r.values.number_of_averages) : QString());
		set_note("delay_max", eff ? QString("effective: %1 (0 = all)").arg(r.values.delay_max) : QString());
	}
	QString valid_note;
	if (m_model->has("file_valid_images") && !fifo)
		valid_note = "with a valid-image file the run uses FIFO (time correlation cannot skip images)";
	else if (!m_model->has("file_valid_images") && flag_value("flg_file_valid_image", false))
		valid_note = "required by flg_file_valid_image 1";
	else if (m_model->has("file_valid_images") && !flag_value("flg_file_valid_image", false))
		valid_note = "read also with flg_file_valid_image 0 (as diffmicro does)";
	if (m_model->remote() && m_model->has("file_valid_images"))
		valid_note += QString(valid_note.isEmpty() ? "" : "; ") + (m_model->remote_valid_known()
			? "read over ssh from " + m_model->remote_label() : "on " + m_model->remote_label() + ": not read (yet)");
	set_note("file_valid_images", valid_note);
	set_note("images_interval", (r.ok && !r.image_files.empty()) ? QString("files %1 .. %2 of %3: %4 images").arg(r.values.first_image).arg(r.values.last_image)
		.arg(r.folder_files.size()).arg(r.image_files.size()) : QString());
	set_note("GRAPH_MODE", flag_value("GRAPH_MODE", false) ? "runs in this program open the Live page; diffmicro itself (and separate / remote runs) shows no graphs: warning in the log" : QString());
	set_note("start", flag_value("start", false) ? QString() : "\"diffmicro <file>\" refuses start 0 (exit code 1); runs from this GUI use --set start=1 (the file is not changed)");
}

void config_form::update_derived(const dmf::validation_result &r)
{
	if (!r.ok)
	{
		QString t = "<i>available when the configuration is valid</i>";
		if (!r.folder_files.empty()) t += QString("<br>image files in path_images: %1").arg(r.folder_files.size());
		m_derived->setText(t);
		return;
	}
	const dmf::user_config &v = r.values;
	const dmf::user_config def;
	const bool fifo_file = flag_value("EXECUTION_MODE", def.execution_mode_fifo);
	const uint64_t n = r.image_files.size();
	const bool remote = m_model->remote();
	const bool files_known = !r.image_files.empty();
	// first image: size from the header (cached); not read for remote images
	if (remote)
	{
		m_size_file.clear();
		m_size_x = m_size_y = 0;
		m_size_bits = 0;
		m_size_error = "remote images: the header is not read here (fetch a frame in the Images page)";
	}
	else
	{
		const QString first = qs(r.image_files.front());
		if (first != m_size_file)
		{
			m_size_file = first;
			m_size_error.clear();
			if (!read_image_size(first, m_size_x, m_size_y, m_size_bits, m_size_error)) m_size_x = m_size_y = 0;
		}
	}
	auto row = [](const QString &k, const QString &val) { return "<tr><td style='padding-right:12px'>" + k + "</td><td>" + val + "</td></tr>"; };
	QString t = "<table>";
	if (files_known)
		t += row("images of the run", QString("<b>%1</b> (files %2 .. %3 of the %4 in path_images%5)").arg(n).arg(v.first_image).arg(v.last_image)
			.arg(r.folder_files.size()).arg(remote ? QString(", listed over ssh") : QString()));
	else
		t += row("images of the run", "<i>not known: the remote folder is not listed yet (or could not be listed)</i>");
	if (remote)
		t += row("image size", "<i>" + m_size_error.toHtmlEscaped() + "</i>");
	else if (m_size_x > 0)
		t += row("image size", QString("%1 x %2%3").arg(m_size_x).arg(m_size_y).arg(m_size_bits ? QString(", %1 bit").arg(m_size_bits) : QString()));
	else
		t += row("image size", "<span style='" + QString(WARNING_STYLE) + "'>first image not usable: " + m_size_error.toHtmlEscaped() + "</span>");
	QString mode = QString(v.execution_mode_fifo ? "FIFO" : "time correlation") + " on " + (v.hardware_cpu ? "CPU" : "GPU");
	if (v.execution_mode_fifo && !fifo_file) mode += " (switched from time correlation: valid-image file)";
	t += row("execution", mode);
	t += row("number_of_averages", QString::number(v.number_of_averages) + (v.execution_mode_fifo ? "" : " (time correlation: all pairs)") +
		((!files_known && v.number_of_averages == 0) ? " (0 = all)" : ""));
	t += row("delay_max", QString::number(v.delay_max) + (v.execution_mode_fifo ? "" : " (ignored in time correlation)") +
		((!files_known && v.delay_max == 0) ? " (0 = all)" : ""));
	t += row("frequency_max", QString::number(v.frequency_max));
	if ((!remote || m_model->remote_valid_known()) && !r.valid_image.empty() && m_model->has("file_valid_images"))
	{
		const size_t bad = std::count(r.valid_image.begin(), r.valid_image.end(), false);
		t += row("valid images", QString("%1 of %2 files flagged invalid").arg(bad).arg(r.valid_image.size()));
	}
	t += "</table><br><b>output files</b><table>";
	QDir outdir(qs(r.outputs.folder));
	auto exists = [&](const std::string &f) { return (!remote && QFileInfo::exists(qs(f))) ? QString(" <i>(exists: replaced only by a complete run)</i>") : QString(); };
	if (remote) t += row("", "<i>remote files on " + m_model->remote_label().toHtmlEscaped() + "</i>");
	if (v.flg_write_power_spectra && files_known)
	{
		std::uint64_t lo, hi;
		dmf::spectra_lag_range(r, lo, hi);
		QString s = QString("%1&lt;lag&gt;.mat, lag %2 .. %3 (%4 files)").arg(qs(r.outputs.spectra_prefix).toHtmlEscaped()).arg(lo).arg(hi).arg(hi - lo + 1);
		if (m_size_x > 0)
			s += ", about " + size_text((double)(hi - lo + 1) * (6.0 + 8.0 * (m_size_y / 2) * (double)(m_size_x)));
		t += row("spectra", s);
	}
	else if (v.flg_write_power_spectra)
		t += row("spectra", qs(r.outputs.spectra_prefix).toHtmlEscaped() + "&lt;lag&gt;.mat <i>(lags known once the remote folder is listed)</i>");
	if (v.flg_write_azimuthal_averages)
	{
		QString s = qs(r.outputs.azimuthal).toHtmlEscaped() + exists(r.outputs.azimuthal);
		if (m_size_x > 0 && m_size_x != m_size_y) s += " <span style='" + QString(WARNING_STYLE) + "'>(not written: the images are not square)</span>";
		t += row("azimuthal averages", s);
	}
	if (v.flg_write_images_average) t += row("image means", qs(r.outputs.means).toHtmlEscaped() + exists(r.outputs.means));
	t += row("time sequence", qs(r.outputs.time_sequence).toHtmlEscaped());
	t += row("log", qs(r.outputs.log).toHtmlEscaped() + exists(r.outputs.log));
	t += "</table>";
	m_derived->setText(t);
}

} // namespace dmgui
