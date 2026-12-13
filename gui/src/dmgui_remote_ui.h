/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_remote_ui.h: dialogs of the remote runs (dmgui_remote.h): the remote profiles (with "Test connection"), the list
of the remote runs started from this GUI (status, re-attach, copy of the results), and the copy of the results of a
remote run into a local folder (then opened in the results viewer).
*/
#ifndef DMGUI_REMOTE_UI_H
#define DMGUI_REMOTE_UI_H

#include "dmgui_remote.h"

#include <QDialog>
#include <QMap>

class QCheckBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTableWidget;

namespace dmgui {

/*!Editing of the remote profiles (saved in the settings on OK).*/
class profiles_dialog : public QDialog
{
	Q_OBJECT
public:
	explicit profiles_dialog(QWidget *parent = nullptr);
	const QVector<remote_profile> &profiles() const { return m_profiles; }
	/*!selects a profile by name (false if none)*/
	bool select(const QString &name);
	QString selected_name() const;
	/*!adds a new profile with default values and selects it*/
	void add_profile();
	void remove_selected();
	/*!editors: name, host, user, identity, diffmicro, work_folder*/
	QLineEdit *field(const QString &key) const { return m_edit.value(key); }
	QSpinBox *port() const { return m_port; }
	QCheckBox *share_connection() const { return m_share; }
	/*!test_connection on the profile of the form; result in test_text()*/
	bool test_selected();
	QString test_text() const;
	/*!saves (false and a message in the dialog if a profile is not usable or two have the same name)*/
	bool save();
	void accept() override;

private:
	void load_form(int k);
	void store_form();
	QVector<remote_profile> m_profiles;
	int m_current = -1;
	bool m_loading = false;
	QListWidget *m_list = nullptr;
	QMap<QString, QLineEdit *> m_edit;
	QSpinBox *m_port = nullptr;
	QCheckBox *m_share = nullptr;
	QLabel *m_test = nullptr;
	QLabel *m_error = nullptr;
};

/*!The remote runs started from this GUI (run records).*/
class remote_runs_dialog : public QDialog
{
	Q_OBJECT
public:
	explicit remote_runs_dialog(QWidget *parent = nullptr);
	/*!reads the records again*/
	void reload();
	/*!asks each computer for the state of its runs recorded as running (one ssh call per run)*/
	void refresh_status();
	QTableWidget *table() const { return m_table; }
	QString selected_id() const;
	bool select_id(const QString &id);
	/*!the run panel is busy: Attach disabled*/
	void set_busy(bool busy);
	/*!Forget: removes the record of run id; with delete_remote, first deletes its run folder on the remote computer
	(delete_remote_run_folder; the record is kept if that fails). The button asks first (forget_question). false: why in
	message.*/
	bool forget(const QString &id, bool delete_remote, QString &message);
	/*!text of the confirmation asked by the Forget button*/
	QString forget_question(const QString &id) const;
	QString info_text() const;

signals:
	void attach_requested(const QString &id);
	void copy_requested(const QString &id);

private:
	void update_buttons();
	QVector<remote_run_record> m_records;
	QMap<QString, QString> m_notes;
	QTableWidget *m_table = nullptr;
	QPushButton *m_attach = nullptr, *m_copy = nullptr, *m_forget = nullptr, *m_refresh = nullptr;
	QLabel *m_info = nullptr;
	bool m_busy = false;
};

/*!Copy of the output files of a remote run (the @result lines of its log) into a local folder. By default the
azimuthal averages, image means, time sequence and log; the spectra (often large) are optional, their number and total
size are shown.*/
class copy_results_dialog : public QDialog
{
	Q_OBJECT
public:
	/*!results: (kind, remote file) of the run; empty: read from the remote log when the dialog is built*/
	copy_results_dialog(const remote_run_record &rec, const QVector<QPair<QString, QString>> &results, QWidget *parent = nullptr);
	~copy_results_dialog() override;

	/*!kinds present, in the order shown*/
	QStringList kinds() const;
	int file_count(const QString &kind) const;
	/*!total size of the files of a kind (-1 if unknown)*/
	qint64 kind_size(const QString &kind) const;
	bool kind_selected(const QString &kind) const;
	void set_kind_selected(const QString &kind, bool on);
	QString destination() const;
	void set_destination(const QString &folder);
	void set_open_when_done(bool on);
	/*!starts the copy (false and the reason in the status if it cannot start)*/
	bool start_copy();
	/*!start_copy and wait for its end; true if every file was copied*/
	bool copy_now(int timeout_ms = 600000);
	bool busy() const;
	QString status_text() const;
	/*!base name of the outputs (for the results viewer)*/
	QString base() const;
	const QStringList &copied() const { return m_copied; }

signals:
	/*!after a complete copy, if "open in the results viewer" is checked*/
	void open_results(const QString &folder, const QString &base);

private:
	void load_results();
	void compute_sizes();
	void update_table();
	remote_run_record m_rec;
	QVector<QPair<QString, QString>> m_results;
	QMap<QString, qint64> m_sizes;   //!<per remote file (-1 unreadable)
	QStringList m_kinds;
	QMap<QString, bool> m_selected;
	QStringList m_copied;
	remote_fetch *m_fetch = nullptr;
	QTableWidget *m_table = nullptr;
	QLineEdit *m_dest = nullptr;
	QCheckBox *m_open = nullptr;
	QPushButton *m_go = nullptr;
	QProgressBar *m_bar = nullptr;
	QLabel *m_status = nullptr, *m_total = nullptr;
	bool m_done_ok = false;
};

/*!Default local folder for the copy of a remote run: <Documents>/diffmicro-remote/<run id> (setting remote_copy_root).*/
QString default_copy_folder(const QString &run_id);

} // namespace dmgui

#endif
