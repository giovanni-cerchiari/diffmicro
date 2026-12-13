/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_config.h: the configuration file user.txt in the GUI.
config_model keeps a dmf::config_document (diffmicro_format): an unchanged file is written back byte for byte, an
edit changes only the line of its field, comments and unknown fields are kept. Validation is dmf::validate_config,
the function used by diffmicro itself (runs and --check), so the form shows the same messages as the program.
config_form is the form: one widget per field, grouped, with the messages next to the fields and the derived values.
*/
#ifndef DMGUI_CONFIG_H
#define DMGUI_CONFIG_H

#include "diffmicro_format.h"

#include <QMap>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <functional>
#include <string>

class QLabel;
class QLineEdit;
class QCheckBox;
class QComboBox;
class QListWidget;
class QPlainTextEdit;
class QTimer;
class QGroupBox;
class QFormLayout;
class QPushButton;

namespace dmgui {

/*!The document being edited.*/
class config_model : public QObject
{
	Q_OBJECT
public:
	explicit config_model(QObject *parent = nullptr);

	/*!New document: every field with diffmicro's defaults (start 1), as the old configuration window wrote it.
	Not saved (no path); not dirty until edited.*/
	void new_document();
	/*!Reads a file (the document's name in the messages is the absolute path, as diffmicro prints it when started
	with that path). false and error if it cannot be read; the current document is then unchanged.*/
	bool open(const QString &path, QString &error);
	/*!Writes the document to its file / to path (which becomes its file).*/
	bool save(QString &error);
	bool save_as(const QString &path, QString &error);
	/*!Writes the current content to path without changing the document's file or dirty state (runs of unsaved
	configurations).*/
	bool write_copy(const QString &path, QString &error) const;

	/*!absolute path of the file ("" for a new document never saved)*/
	const QString &path() const { return m_path; }
	bool has_file() const { return !m_path.isEmpty(); }
	/*!true if the content differs from the file as read or last saved (or, for a new document, from its initial content)*/
	bool dirty() const;
	/*!file name or "untitled"*/
	QString display_name() const;

	const dmf::config_document &document() const { return m_doc; }
	/*!text of the field (dmf::config_document::get, "" if absent) and its presence*/
	QString value(const QString &field) const;
	bool has(const QString &field) const;
	/*!Sets the field (the line of its last occurrence; appended if absent). Nothing changes if the trimmed text is
	already the value of the field. Emits changed(field).*/
	void set_value(const QString &field, const QString &text);
	/*!Removes the field from the document (its lines).*/
	void remove_field(const QString &field);

	/*!dmf::parse_fields + dmf::validate_config with diffmicro's defaults as base values: the same messages, in the
	same order, as "diffmicro --check <file>" prints on the standard error for this content (relative paths are
	resolved from the folder of the file, which is the working directory of the runs).*/
	dmf::validation_result validate() const;
	/*!folder used for relative paths (the folder of the file, else the current directory)*/
	QString base_folder() const;

	/*!Remote paths (a run on another computer): validate() checks path_images, path_output and file_valid_images
	as text only (dmf::validate_options check_files false, '/' separator); the image files of path_images are
	those given by set_remote_files (listed over ssh) when known. label: "profile (user@host)" for the form;
	"" = local paths (default).*/
	void set_remote(const QString &label);
	bool remote() const { return !m_remote_label.isEmpty(); }
	const QString &remote_label() const { return m_remote_label; }
	/*!image files of the remote path_images (full paths, diffmicro's order) for path, or forget them (known false)*/
	void set_remote_files(const QString &path_images, const QStringList &files, bool known);
	/*!path_images the remote files were listed for ("" if none)*/
	const QString &remote_files_path() const { return m_remote_files_path; }
	/*!content of the remote file_valid_images path (read over ssh), used by validate() as the local file would be
	(dmf::validate_options::valid_images_text); known false: not read, forget an earlier content*/
	void set_remote_valid_text(const QString &path, const QByteArray &text, bool known);
	/*!file_valid_images the remote content was read for ("" if none)*/
	const QString &remote_valid_path() const { return m_remote_valid_path; }
	/*!the remote valid-image file of the current file_valid_images has been read*/
	bool remote_valid_known() const { return m_remote_valid_known && m_remote_valid_path == value("file_valid_images"); }

signals:
	/*!field: the field edited, "" when the whole document changed (new / open)*/
	void changed(const QString &field);
	void dirty_changed(bool dirty);
	void path_changed(const QString &path);

private:
	void emit_changes(const QString &field, bool was_dirty);
	dmf::config_document m_doc;
	QString m_path;
	std::string m_saved;
	QString m_remote_label;
	QString m_remote_files_path;
	std::vector<std::string> m_remote_files;
	bool m_remote_files_known = false;
	QString m_remote_valid_path;
	std::string m_remote_valid_text;
	bool m_remote_valid_known = false;
};

/*!Help text of each field (also the tool tips of the form).*/
QString field_help(const QString &field);

/*!The form.*/
class config_form : public QWidget
{
	Q_OBJECT
public:
	explicit config_form(config_model *model, QWidget *parent = nullptr);

	/*!Validates now (the form validates by itself 250 ms after an edit) and updates messages, derived values and
	the enabled state of the fields.*/
	void validate_now();
	/*!result of the last validation*/
	const dmf::validation_result &last_result() const { return m_result; }

	/*!the editor widget of a field (QLineEdit, QCheckBox, QComboBox, or a container for images_interval)*/
	QWidget *editor(const QString &field) const;
	QLineEdit *line_edit(const QString &field) const;
	QCheckBox *check_box(const QString &field) const;
	QComboBox *combo_box(const QString &field) const;
	/*!images_interval: the two edits*/
	QLineEdit *interval_edit(int k) const { return m_interval[k]; }
	/*!text of the message label of a field ("" if none) and of the note (mode-dependent remarks)*/
	QString field_message(const QString &field) const;
	QString field_note(const QString &field) const;
	/*!all messages, as diffmicro prints them (dmf::message_text), in order*/
	QStringList messages() const;
	/*!plain text of the derived values panel*/
	QString derived_text() const;
	/*!the panel with the lines of the file that are not fields (comments, unknown fields)*/
	QString other_lines_text() const;

	/*!Reads every widget again from the model (after new / open, or an edit made elsewhere).*/
	void reload();
	/*!Shows / hides the "remote paths" banner and the local folder pickers (after config_model::set_remote), then
	validates.*/
	void update_remote_mode();
	/*!text of the remote banner ("" when local)*/
	QString remote_banner_text() const;

signals:
	/*!after each validation*/
	void validated(const dmf::validation_result &r);

private:
	struct field_ui
	{
		QString name;
		QWidget *editor = nullptr;
		QLabel *message = nullptr;
		QLabel *note = nullptr;
		QLabel *label = nullptr;
		std::function<void()> load;
	};
	void add_line_field(QFormLayout *form, const QString &name, const QString &label, const QString &placeholder,
		bool whole_number, int browse /*0 none, 1 folder, 2 file*/);
	void add_flag_field(QFormLayout *form, const QString &name, const QString &label, const QString &text);
	void add_choice_field(QFormLayout *form, const QString &name, const QString &label, const QString &text1, const QString &text0);
	void add_interval_field(QFormLayout *form);
	void add_row(QFormLayout *form, field_ui &f, const QString &label, QWidget *editor_row);
	void update_notes(const dmf::validation_result &r);
	void update_derived(const dmf::validation_result &r);
	void set_note(const QString &field, const QString &text);
	bool flag_value(const QString &field, bool def) const;

	config_model *m_model;
	QMap<QString, field_ui> m_fields;
	QLineEdit *m_interval[2] = { nullptr, nullptr };
	QListWidget *m_messages = nullptr;
	QLabel *m_derived = nullptr;
	QPlainTextEdit *m_other = nullptr;
	QLabel *m_summary = nullptr;
	QLabel *m_remote_banner = nullptr;
	QList<QPushButton *> m_browse_buttons;
	QTimer *m_timer = nullptr;
	dmf::validation_result m_result;
	bool m_loading = false;
	// first image size cache (header read)
	QString m_size_file;
	unsigned int m_size_x = 0, m_size_y = 0;
	int m_size_bits = 0;
	QString m_size_error;
};

} // namespace dmgui

#endif
