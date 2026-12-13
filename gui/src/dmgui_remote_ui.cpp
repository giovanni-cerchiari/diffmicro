/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_remote_ui.h"

#include <QApplication>
#include <QCheckBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QSettings>
#include <QSpinBox>
#include <QStandardPaths>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

namespace dmgui {

namespace {

QString size_text(double bytes)
{
	if (bytes < 0) return "?";
	const char *u[] = { "bytes", "KiB", "MiB", "GiB", "TiB" };
	int k = 0;
	while (bytes >= 1024.0 && k < 4) { bytes /= 1024.0; ++k; }
	return QString::number(bytes, 'g', (k == 0) ? 10 : 3) + " " + u[k];
}

QString kind_title(const QString &kind)
{
	if (kind == "azimuthal") return "azimuthal averages (_dinamics.mat)";
	if (kind == "means") return "image means (_average.vet)";
	if (kind == "time_sequence") return "time sequence (_time_sequence.txt)";
	if (kind == "log") return "log (_log.txt)";
	if (kind == "spectra") return "spectra (_spectrum_<lag>.mat)";
	return kind;
}

QString base_name(const QString &remote_file)
{
	const int s = remote_file.lastIndexOf('/');
	return (s >= 0) ? remote_file.mid(s + 1) : remote_file;
}

} // namespace

QString default_copy_folder(const QString &run_id)
{
	QString root = QSettings().value("remote_copy_root").toString();
	if (root.isEmpty()) root = QDir(QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation)).filePath("diffmicro-remote");
	return QDir(root).filePath(run_id);
}

//============================================================================================================
// profiles

profiles_dialog::profiles_dialog(QWidget *parent) : QDialog(parent)
{
	setWindowTitle("Remote computers (ssh profiles)");
	m_profiles = load_profiles();
	QVBoxLayout *lay = new QVBoxLayout(this);
	QHBoxLayout *mid = new QHBoxLayout;
	QVBoxLayout *left = new QVBoxLayout;
	m_list = new QListWidget(this);
	m_list->setMinimumWidth(180);
	left->addWidget(m_list, 1);
	QHBoxLayout *lb = new QHBoxLayout;
	QPushButton *add = new QPushButton("Add", this);
	QPushButton *rem = new QPushButton("Remove", this);
	lb->addWidget(add);
	lb->addWidget(rem);
	left->addLayout(lb);
	mid->addLayout(left);

	QGroupBox *g = new QGroupBox("Profile", this);
	QFormLayout *f = new QFormLayout(g);
	auto line = [&](const QString &key, const QString &label, const QString &ph, const QString &tip) {
		QLineEdit *e = new QLineEdit(g);
		e->setPlaceholderText(ph);
		e->setToolTip(tip);
		f->addRow(label, e);
		m_edit.insert(key, e);
		connect(e, &QLineEdit::textEdited, this, [this]() { store_form(); });
		return e;
	};
	line("name", "name", "e.g. gpu-server", "name shown in the Run page");
	line("host", "host", "host name, address or Host alias of ~/.ssh/config", "the computer that runs diffmicro");
	line("user", "user", "empty: ssh's default (~/.ssh/config or your local user name)", "login name on the remote computer");
	m_port = new QSpinBox(g);
	m_port->setRange(0, 65535);
	m_port->setSpecialValueText("default (22 or ~/.ssh/config)");
	f->addRow("port", m_port);
	connect(m_port, QOverload<int>::of(&QSpinBox::valueChanged), this, [this]() { store_form(); });
	QWidget *idrow = new QWidget(g);
	QHBoxLayout *idl = new QHBoxLayout(idrow);
	idl->setContentsMargins(0, 0, 0, 0);
	QLineEdit *id = new QLineEdit(idrow);
	id->setPlaceholderText("empty: ssh's default keys and the ssh agent");
	id->setToolTip("private key file on THIS computer (ssh -i); a key with a passphrase must be loaded in the ssh agent");
	QPushButton *idb = new QPushButton("...", idrow);
	idb->setMaximumWidth(34);
	idl->addWidget(id, 1);
	idl->addWidget(idb);
	f->addRow("identity file", idrow);
	m_edit.insert("identity", id);
	connect(id, &QLineEdit::textEdited, this, [this]() { store_form(); });
	connect(idb, &QPushButton::clicked, this, [this, id]() {
		const QString p = QFileDialog::getOpenFileName(this, "private key", QDir::home().filePath(".ssh"));
		if (!p.isEmpty()) { id->setText(QDir::toNativeSeparators(p)); store_form(); }
	});
	line("diffmicro", "remote diffmicro", "diffmicro (on the remote PATH) or a full path, ~/ allowed",
		"the diffmicro program on the remote computer; a non-interactive ssh shell may have a shorter PATH than a terminal: "
		"give the full path if Test connection does not find it");
	line("work_folder", "remote work folder", "~/diffmicro-runs", "folder of the remote runs (created if needed): one sub-folder per run "
		"with the configuration, the log, the process id and the exit code; relative paths of user.txt are relative to it");
	m_share = new QCheckBox("share one ssh connection between the calls (ControlMaster)", g);
	m_share->setToolTip(connection_sharing_supported()
		? "the listing, frames, status, stop and copies reuse one connection (no new login each time); the connection "
		  "closes 120 s after the last use. Turned off by itself for the session if the connection sharing fails"
		: "not available with the OpenSSH client of Windows");
	f->addRow(QString(), m_share);
	connect(m_share, &QCheckBox::toggled, this, [this]() { store_form(); });
	QPushButton *test = new QPushButton("Test connection", g);
	test->setToolTip("ssh <host> <remote diffmicro> --version (keys only: never asks for a password)");
	m_test = new QLabel(g);
	m_test->setWordWrap(true);
	m_test->setTextInteractionFlags(Qt::TextSelectableByMouse);
	f->addRow(test, m_test);
	mid->addWidget(g, 1);
	lay->addLayout(mid, 1);

	QLabel *info = new QLabel(
		"The GUI runs the OpenSSH client (" + ssh_program().toHtmlEscaped() + ") with <b>BatchMode=yes</b>: login with keys or the ssh "
		"agent only, no password is asked for or stored. Before the first use: create a key (ssh-keygen), install it on the "
		"remote computer (ssh-copy-id user@host), and connect once in a terminal (ssh user@host) to check and accept its host key. "
		"The remote computer needs a POSIX shell and diffmicro.", this);
	info->setWordWrap(true);
	info->setTextFormat(Qt::RichText);
	lay->addWidget(info);
	m_error = new QLabel(this);
	m_error->setStyleSheet("color: #b00020;");
	m_error->setWordWrap(true);
	lay->addWidget(m_error);
	QDialogButtonBox *bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
	lay->addWidget(bb);
	connect(bb, &QDialogButtonBox::accepted, this, &profiles_dialog::accept);
	connect(bb, &QDialogButtonBox::rejected, this, &profiles_dialog::reject);
	connect(add, &QPushButton::clicked, this, [this]() { add_profile(); });
	connect(rem, &QPushButton::clicked, this, [this]() { remove_selected(); });
	connect(test, &QPushButton::clicked, this, [this]() { test_selected(); });
	connect(m_list, &QListWidget::currentRowChanged, this, [this](int k) { if (!m_loading) load_form(k); });

	for (const remote_profile &p : m_profiles) m_list->addItem(p.name);
	if (!m_profiles.isEmpty()) m_list->setCurrentRow(0);
	else load_form(-1);
	resize(820, 520);
}

void profiles_dialog::load_form(int k)
{
	m_loading = true;
	m_current = (k >= 0 && k < m_profiles.size()) ? k : -1;
	const remote_profile p = (m_current >= 0) ? m_profiles[m_current] : remote_profile();
	m_edit["name"]->setText(m_current >= 0 ? p.name : QString());
	m_edit["host"]->setText(m_current >= 0 ? p.host : QString());
	m_edit["user"]->setText(p.user);
	m_edit["identity"]->setText(p.identity);
	m_edit["diffmicro"]->setText(m_current >= 0 ? p.diffmicro : QString());
	m_edit["work_folder"]->setText(m_current >= 0 ? p.work_folder : QString());
	m_port->setValue(p.port);
	m_share->setChecked(connection_sharing_supported() && p.share_connection);
	for (QLineEdit *e : m_edit) e->setEnabled(m_current >= 0);
	m_port->setEnabled(m_current >= 0);
	m_share->setEnabled(m_current >= 0 && connection_sharing_supported());
	m_test->clear();
	m_loading = false;
}

void profiles_dialog::store_form()
{
	if (m_loading || m_current < 0) return;
	remote_profile &p = m_profiles[m_current];
	p.name = m_edit["name"]->text().trimmed();
	p.host = m_edit["host"]->text().trimmed();
	p.user = m_edit["user"]->text().trimmed();
	p.identity = m_edit["identity"]->text().trimmed();
	p.diffmicro = m_edit["diffmicro"]->text().trimmed();
	p.work_folder = m_edit["work_folder"]->text().trimmed();
	p.port = m_port->value();
	if (connection_sharing_supported()) p.share_connection = m_share->isChecked();
	m_loading = true;
	if (QListWidgetItem *it = m_list->item(m_current)) it->setText(p.name.isEmpty() ? QString("(no name)") : p.name);
	m_loading = false;
}

bool profiles_dialog::select(const QString &name)
{
	for (int k = 0; k < m_profiles.size(); ++k)
		if (m_profiles[k].name == name) { m_list->setCurrentRow(k); return true; }
	return false;
}

QString profiles_dialog::selected_name() const
{
	return (m_current >= 0) ? m_profiles[m_current].name : QString();
}

void profiles_dialog::add_profile()
{
	remote_profile p;
	int n = 1;
	auto taken = [&](const QString &nm) { for (const remote_profile &q : m_profiles) if (q.name == nm) return true; return false; };
	do p.name = QString("remote %1").arg(n++); while (taken(p.name));
	m_profiles << p;
	m_loading = true;
	m_list->addItem(p.name);
	m_loading = false;
	m_list->setCurrentRow(m_profiles.size() - 1);
	m_edit["host"]->setFocus();
}

void profiles_dialog::remove_selected()
{
	if (m_current < 0) return;
	const int k = m_current;
	m_profiles.remove(k);
	m_loading = true;
	delete m_list->takeItem(k);
	m_loading = false;
	const int next = std::min(k, (int)(m_profiles.size()) - 1);
	m_list->setCurrentRow(next);
	load_form(next);
}

bool profiles_dialog::test_selected()
{
	if (m_current < 0) return false;
	store_form();
	m_test->setText("connecting ...");
	m_test->setStyleSheet("");
	QString version, message;
	const bool ok = test_connection(m_profiles[m_current], version, message);
	const QString sharing = connection_sharing_note(m_profiles[m_current]);
	m_test->setText((ok ? ("OK: " + version) : message) + (sharing.isEmpty() ? QString() : ("\n" + sharing.left(300))));
	m_test->setStyleSheet(ok ? "color: #207020;" : "color: #b00020;");
	if (ok) QSettings().setValue("remote_versions/" + m_profiles[m_current].name, version);
	return ok;
}

QString profiles_dialog::test_text() const { return m_test->text(); }

bool profiles_dialog::save()
{
	store_form();
	QStringList names;
	for (const remote_profile &p : m_profiles)
	{
		const QString why = p.problem();
		if (!why.isEmpty()) { m_error->setText("profile \"" + p.name + "\": " + why); select(p.name); return false; }
		if (names.contains(p.name)) { m_error->setText("two profiles are named \"" + p.name + "\""); return false; }
		names << p.name;
	}
	save_profiles(m_profiles);
	m_error->clear();
	return true;
}

void profiles_dialog::accept()
{
	if (save()) QDialog::accept();
}

//============================================================================================================
// remote runs

remote_runs_dialog::remote_runs_dialog(QWidget *parent) : QDialog(parent)
{
	setWindowTitle("Remote runs");
	QVBoxLayout *lay = new QVBoxLayout(this);
	m_info = new QLabel("Runs started on remote computers from this GUI. A run goes on when the GUI is closed or the connection "
		"drops: Attach follows it again in the Run page; Copy results copies its output files into a local folder.", this);
	m_info->setWordWrap(true);
	lay->addWidget(m_info);
	m_table = new QTableWidget(0, 7, this);
	m_table->setHorizontalHeaderLabels({ "run", "computer", "started", "state", "exit code", "remote output folder", "local copy" });
	m_table->setSelectionBehavior(QAbstractItemView::SelectRows);
	m_table->setSelectionMode(QAbstractItemView::SingleSelection);
	m_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
	m_table->horizontalHeader()->setStretchLastSection(true);
	m_table->verticalHeader()->hide();
	lay->addWidget(m_table, 1);
	QHBoxLayout *b = new QHBoxLayout;
	m_refresh = new QPushButton("Refresh state", this);
	m_refresh->setToolTip("ask the remote computers whether the runs recorded as running have ended (one ssh call per run)");
	m_attach = new QPushButton("Attach", this);
	m_attach->setToolTip("follow the run in the Run page (progress, log, Stop)");
	m_copy = new QPushButton("Copy results...", this);
	m_forget = new QPushButton("Forget", this);
	m_forget->setToolTip("remove the run from this list; asks whether its folder on the remote computer (configuration copy, "
		"log, pid, exit code) is deleted too. The output files are never deleted");
	QPushButton *close = new QPushButton("Close", this);
	b->addWidget(m_refresh);
	b->addWidget(m_attach);
	b->addWidget(m_copy);
	b->addWidget(m_forget);
	b->addStretch(1);
	b->addWidget(close);
	lay->addLayout(b);
	connect(close, &QPushButton::clicked, this, &QDialog::accept);
	connect(m_refresh, &QPushButton::clicked, this, [this]() { refresh_status(); });
	connect(m_attach, &QPushButton::clicked, this, [this]() { const QString id = selected_id(); if (!id.isEmpty()) emit attach_requested(id); });
	connect(m_copy, &QPushButton::clicked, this, [this]() { const QString id = selected_id(); if (!id.isEmpty()) emit copy_requested(id); });
	connect(m_forget, &QPushButton::clicked, this, [this]() {
		const QString id = selected_id();
		if (id.isEmpty()) return;
		QMessageBox box(QMessageBox::Question, "Forget " + id, forget_question(id), QMessageBox::NoButton, this);
		QPushButton *only = box.addButton("Forget only", QMessageBox::AcceptRole);
		QPushButton *both = box.addButton("Forget and delete the remote folder", QMessageBox::DestructiveRole);
		box.addButton(QMessageBox::Cancel);
		box.setDefaultButton(only);
		box.exec();
		if (box.clickedButton() != only && box.clickedButton() != both) return;
		QString message;
		const bool ok = forget(id, box.clickedButton() == both, message);
		if (!ok) QMessageBox::warning(this, "Forget " + id, message);
	});
	connect(m_table, &QTableWidget::itemSelectionChanged, this, [this]() { update_buttons(); });
	reload();
	resize(1100, 420);
}

QString remote_runs_dialog::forget_question(const QString &id) const
{
	remote_run_record r;
	if (!load_run_record(id, r)) return "no run " + id;
	QString t = "Remove the run " + id + " from this list?\n\nIts folder on " + r.profile.destination() + ":\n    " + r.run_dir +
		"\n(copy of the configuration, log, process id, exit code) can be deleted too. The output files in " +
		(r.output_folder.isEmpty() ? QString("path_output") : r.output_folder) + " are never deleted.";
	if (r.state == "running") t += "\n\nThe run is recorded as still running: its folder is not deleted while it goes on (Refresh state first).";
	return t;
}

bool remote_runs_dialog::forget(const QString &id, bool delete_remote, QString &message)
{
	remote_run_record r;
	if (!load_run_record(id, r)) { message = "no run " + id; return false; }
	message.clear();
	if (delete_remote)
	{
		QApplication::setOverrideCursor(Qt::WaitCursor);
		const bool ok = delete_remote_run_folder(r, message);
		QApplication::restoreOverrideCursor();
		if (!ok)
		{
			message = "The run was not forgotten: " + message;
			m_info->setText(message);
			return false;
		}
	}
	remove_run_record(id);
	m_info->setText("run " + id + " forgotten" + (message.isEmpty() ? QString() : ("; " + message)));
	reload();
	return true;
}

QString remote_runs_dialog::info_text() const { return m_info->text(); }

void remote_runs_dialog::reload()
{
	const QString sel = selected_id();
	m_records = load_run_records();
	m_table->setRowCount(m_records.size());
	for (int i = 0; i < m_records.size(); ++i)
	{
		const remote_run_record &r = m_records[i];
		QString state = r.state;
		if (m_notes.contains(r.id)) state += " (" + m_notes[r.id] + ")";
		const QStringList cols = { r.id, r.profile.name + " (" + r.profile.destination() + ")", r.started.toString("yyyy-MM-dd hh:mm:ss"),
			state, (r.state == "finished") ? QString::number(r.exit_code) : QString(), r.output_folder, r.local_copy };
		for (int c = 0; c < cols.size(); ++c) m_table->setItem(i, c, new QTableWidgetItem(cols[c]));
	}
	m_table->resizeColumnsToContents();
	if (!sel.isEmpty()) select_id(sel);
	else if (!m_records.isEmpty()) m_table->selectRow(0);
	update_buttons();
}

void remote_runs_dialog::refresh_status()
{
	m_notes.clear();
	for (remote_run_record &r : m_records)
	{
		if (r.state != "running") continue;
		const ssh_result s = ssh_run(r.profile, script_status(r.run_dir, r.pid), QByteArray(), 30000);
		if (!s.ok()) { m_notes[r.id] = "not reachable: " + s.problem; continue; }
		const QString out = QString::fromLocal8Bit(s.out);
		const QRegularExpressionMatch m = QRegularExpression("@@dmgui-status (\\w+)(?: rc=(-?\\d+))?").match(out);
		if (!m.hasMatch()) { m_notes[r.id] = "unexpected answer"; continue; }
		const QString st = m.captured(1);
		if (st == "running") continue;
		r.state = st;
		if (st == "finished") r.exit_code = m.captured(2).toInt();
		save_run_record(r);
	}
	reload();
}

QString remote_runs_dialog::selected_id() const
{
	const int row = m_table->currentRow();
	const QList<QTableWidgetItem *> sel = m_table->selectedItems();
	if (sel.isEmpty() || row < 0 || row >= m_records.size()) return QString();
	return m_records[row].id;
}

bool remote_runs_dialog::select_id(const QString &id)
{
	for (int i = 0; i < m_records.size(); ++i)
		if (m_records[i].id == id) { m_table->selectRow(i); return true; }
	return false;
}

void remote_runs_dialog::set_busy(bool busy)
{
	m_busy = busy;
	update_buttons();
}

void remote_runs_dialog::update_buttons()
{
	const int row = m_table->currentRow();
	const bool any = !selected_id().isEmpty();
	const bool running = any && m_records[row].state == "running";
	const bool finished_ok = any && m_records[row].state == "finished" && m_records[row].exit_code == 0;
	m_attach->setEnabled(any && !m_busy && (running || m_records[row].state == "finished"));
	m_copy->setEnabled(finished_ok);
	m_forget->setEnabled(any);
	m_attach->setToolTip(running ? "follow the run in the Run page" : "show the log and the final state of the run in the Run page");
}

//============================================================================================================
// copy of the results

copy_results_dialog::copy_results_dialog(const remote_run_record &rec, const QVector<QPair<QString, QString>> &results, QWidget *parent)
	: QDialog(parent), m_rec(rec), m_results(results)
{
	setWindowTitle("Copy the results of " + rec.id);
	QVBoxLayout *lay = new QVBoxLayout(this);
	QLabel *head = new QLabel(QString("Run <b>%1</b> on <b>%2</b>: output folder %3").arg(rec.id.toHtmlEscaped(),
		rec.profile.destination().toHtmlEscaped(), rec.output_folder.toHtmlEscaped()), this);
	head->setWordWrap(true);
	lay->addWidget(head);
	m_table = new QTableWidget(0, 4, this);
	m_table->setHorizontalHeaderLabels({ "copy", "output", "files", "size" });
	m_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
	m_table->setSelectionMode(QAbstractItemView::NoSelection);
	m_table->horizontalHeader()->setStretchLastSection(true);
	m_table->verticalHeader()->hide();
	lay->addWidget(m_table, 1);
	m_total = new QLabel(this);
	lay->addWidget(m_total);
	QHBoxLayout *d = new QHBoxLayout;
	d->addWidget(new QLabel("local folder", this));
	m_dest = new QLineEdit(default_copy_folder(rec.id), this);
	QPushButton *browse = new QPushButton("...", this);
	browse->setMaximumWidth(34);
	d->addWidget(m_dest, 1);
	d->addWidget(browse);
	lay->addLayout(d);
	m_open = new QCheckBox("open in the results viewer when copied", this);
	m_open->setChecked(true);
	lay->addWidget(m_open);
	m_bar = new QProgressBar(this);
	m_bar->setRange(0, 1000);
	m_bar->setValue(0);
	lay->addWidget(m_bar);
	m_status = new QLabel(this);
	m_status->setWordWrap(true);
	lay->addWidget(m_status);
	QHBoxLayout *b = new QHBoxLayout;
	m_go = new QPushButton("Copy", this);
	QPushButton *close = new QPushButton("Close", this);
	b->addStretch(1);
	b->addWidget(m_go);
	b->addWidget(close);
	lay->addLayout(b);
	connect(browse, &QPushButton::clicked, this, [this]() {
		const QString p = QFileDialog::getExistingDirectory(this, "local folder for the results", m_dest->text());
		if (!p.isEmpty()) m_dest->setText(QDir::toNativeSeparators(p));
	});
	connect(m_go, &QPushButton::clicked, this, [this]() { if (busy()) m_fetch->cancel(); else start_copy(); });
	connect(close, &QPushButton::clicked, this, [this]() { if (m_fetch && m_fetch->busy()) m_fetch->cancel(); accept(); });
	connect(m_table, &QTableWidget::itemChanged, this, [this](QTableWidgetItem *it) {
		if (it->column() != 0) return;
		const QString kind = it->data(Qt::UserRole).toString();
		const bool on = it->checkState() == Qt::Checked;
		if (m_selected.value(kind) != on) { m_selected[kind] = on; update_table(); }
	});

	if (m_results.isEmpty()) load_results();
	compute_sizes();
	update_table();
	resize(760, 420);
}

copy_results_dialog::~copy_results_dialog() {}

void copy_results_dialog::load_results()
{
	m_status->setText("reading the remote log ...");
	const ssh_result r = ssh_run(m_rec.profile, script_log_from(m_rec.run_dir, 0), QByteArray(), 60000);
	if (!r.ok()) { m_status->setText("cannot read the remote log: " + r.problem); return; }
	m_results = result_files_of_log(QString::fromLocal8Bit(r.out));
	m_status->setText(m_results.isEmpty() ? QString("no output files in the log (@result lines): the run did not end successfully") : QString());
}

void copy_results_dialog::compute_sizes()
{
	static const QStringList order = { "azimuthal", "means", "time_sequence", "log", "spectra" };
	m_kinds.clear();
	for (const QString &k : order)
		for (const auto &r : m_results) if (r.first == k) { m_kinds << k; break; }
	for (const auto &r : m_results) if (!m_kinds.contains(r.first)) m_kinds << r.first;
	for (const QString &k : m_kinds) if (!m_selected.contains(k)) m_selected[k] = (k != "spectra");
	if (m_results.isEmpty()) return;
	QByteArray list;
	for (const auto &r : m_results) list += r.second.toLocal8Bit() + '\n';
	const ssh_result s = ssh_run(m_rec.profile, script_sizes(m_rec.profile), list, 60000);
	if (!s.ok()) { m_status->setText("cannot read the file sizes: " + s.problem); return; }
	const QList<QByteArray> lines = s.out.split('\n');
	for (int i = 0; i < m_results.size() && i < lines.size(); ++i)
	{
		bool ok = false;
		const qint64 v = lines[i].trimmed().toLongLong(&ok);
		m_sizes[m_results[i].second] = ok ? v : -1;
	}
}

QStringList copy_results_dialog::kinds() const { return m_kinds; }

int copy_results_dialog::file_count(const QString &kind) const
{
	int n = 0;
	for (const auto &r : m_results) if (r.first == kind) ++n;
	return n;
}

qint64 copy_results_dialog::kind_size(const QString &kind) const
{
	qint64 t = 0;
	for (const auto &r : m_results)
	{
		if (r.first != kind) continue;
		const qint64 s = m_sizes.value(r.second, -1);
		if (s < 0) return -1;
		t += s;
	}
	return t;
}

bool copy_results_dialog::kind_selected(const QString &kind) const { return m_selected.value(kind); }

void copy_results_dialog::set_kind_selected(const QString &kind, bool on)
{
	m_selected[kind] = on;
	update_table();
}

QString copy_results_dialog::destination() const { return QDir::fromNativeSeparators(m_dest->text().trimmed()); }
void copy_results_dialog::set_destination(const QString &folder) { m_dest->setText(QDir::toNativeSeparators(folder)); }
void copy_results_dialog::set_open_when_done(bool on) { m_open->setChecked(on); }
bool copy_results_dialog::busy() const { return m_fetch && m_fetch->busy(); }
QString copy_results_dialog::status_text() const { return m_status->text(); }

QString copy_results_dialog::base() const
{
	if (!m_rec.output_base.isEmpty()) return m_rec.output_base;
	for (const auto &r : m_results)
		if (r.first == "log") { QString b = base_name(r.second); b.chop(QString("_log.txt").size()); return b; }
	return QString();
}

void copy_results_dialog::update_table()
{
	m_table->blockSignals(true);
	m_table->setRowCount(m_kinds.size());
	qint64 total = 0;
	int nfiles = 0;
	bool unknown = false;
	for (int i = 0; i < m_kinds.size(); ++i)
	{
		const QString &k = m_kinds[i];
		QTableWidgetItem *c = new QTableWidgetItem;
		c->setFlags(Qt::ItemIsUserCheckable | Qt::ItemIsEnabled);
		c->setCheckState(m_selected.value(k) ? Qt::Checked : Qt::Unchecked);
		c->setData(Qt::UserRole, k);
		m_table->setItem(i, 0, c);
		m_table->setItem(i, 1, new QTableWidgetItem(kind_title(k)));
		m_table->setItem(i, 2, new QTableWidgetItem(QString::number(file_count(k))));
		const qint64 s = kind_size(k);
		m_table->setItem(i, 3, new QTableWidgetItem(size_text((double)(s))));
		if (m_selected.value(k))
		{
			nfiles += file_count(k);
			if (s < 0) unknown = true;
			else total += s;
		}
	}
	m_table->resizeColumnsToContents();
	m_table->blockSignals(false);
	m_total->setText(QString("selected: %1 files, %2%3").arg(nfiles).arg(size_text((double)(total))).arg(unknown ? " (some sizes unknown)" : ""));
	m_go->setEnabled(!m_results.isEmpty());
}

bool copy_results_dialog::start_copy()
{
	if (busy()) return false;
	const QString dest = destination();
	if (dest.isEmpty()) { m_status->setText("choose a local folder"); return false; }
	if (!QDir().mkpath(dest)) { m_status->setText("cannot create the folder " + dest); return false; }
	QVector<QPair<QString, QString>> files;
	qint64 total = 0;
	for (const auto &r : m_results)
	{
		if (!m_selected.value(r.first)) continue;
		files << qMakePair(r.second, QDir(dest).filePath(base_name(r.second)));
		total += std::max<qint64>(0, m_sizes.value(r.second, 0));
	}
	if (files.isEmpty()) { m_status->setText("nothing selected"); return false; }
	if (!m_fetch)
	{
		m_fetch = new remote_fetch(this);
		connect(m_fetch, &remote_fetch::progress, this, [this](qint64 b, qint64 t, int fd, int ft) {
			m_bar->setValue(t > 0 ? (int)(1000.0 * (double)(b) / (double)(t)) : (ft > 0 ? 1000 * fd / ft : 0));
			m_status->setText(QString("copying: %1 of %2 files, %3").arg(fd).arg(ft).arg(size_text((double)(b))));
		});
		connect(m_fetch, &remote_fetch::finished, this, [this, dest](bool ok, const QString &msg) {
			m_go->setText("Copy");
			m_copied = m_fetch->copied();
			m_done_ok = ok;
			if (!ok) { m_status->setText("copy failed: " + msg); m_status->setStyleSheet("color: #b00020;"); return; }
			m_bar->setValue(1000);
			m_status->setText(QString("%1 files copied to %2").arg(m_copied.size()).arg(QDir::toNativeSeparators(dest)));
			m_status->setStyleSheet("color: #207020;");
			remote_run_record r;
			if (load_run_record(m_rec.id, r)) { r.local_copy = dest; save_run_record(r); }
			if (m_open->isChecked()) emit open_results(dest, base());
		});
	}
	m_done_ok = false;
	m_status->setStyleSheet("");
	m_status->setText("copying ...");
	m_go->setText("Cancel");
	return m_fetch->start(m_rec.profile, files, total);
}

bool copy_results_dialog::copy_now(int timeout_ms)
{
	if (!start_copy()) return false;
	QEventLoop loop;
	connect(m_fetch, &remote_fetch::finished, &loop, &QEventLoop::quit);
	QTimer::singleShot(timeout_ms, &loop, &QEventLoop::quit);
	if (m_fetch->busy()) loop.exec();
	return m_done_ok;
}

} // namespace dmgui
