/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_main_window.h: the main window: pages Configuration, Images, Run, Results; menus; settings (QSettings:
diffmicro executable, recent files, window layout).
*/
#ifndef DMGUI_MAIN_WINDOW_H
#define DMGUI_MAIN_WINDOW_H

#include <QMainWindow>
#include <QStringList>

class QTabWidget;
class QMenu;
class QLabel;
class QAction;

namespace dmgui {

class config_model;
class config_form;
class image_browser;
class run_panel;
class results_view;

class main_window : public QMainWindow
{
	Q_OBJECT
public:
	/*!pages, in tab order*/
	enum page { PAGE_CONFIG = 0, PAGE_IMAGES = 1, PAGE_RUN = 2, PAGE_RESULTS = 3 };

	explicit main_window(QWidget *parent = nullptr);
	~main_window() override;

	/*!Opens a configuration (asks to save unsaved changes first when interactive). Adds it to the recent files.*/
	bool open_config(const QString &path);
	/*!Save / Save as; with an empty path Save as asks for one (dialog).*/
	bool save_config();
	bool save_config_as(const QString &path = QString());
	void new_config();
	bool open_results(const QString &folder, const QString &base = QString());

	config_model *model() const { return m_model; }
	config_form *form() const { return m_form; }
	image_browser *browser() const { return m_browser; }
	run_panel *runner() const { return m_run; }
	results_view *results() const { return m_results; }
	QTabWidget *pages() const { return m_tabs; }
	const QStringList &recent_files() const { return m_recent; }

	/*!false: no question on close / open (unsaved changes discarded, a run in progress is stopped). Tests, screenshots.*/
	void set_interactive(bool on) { m_interactive = on; }
	/*!Saves every page (and the sub-pages of the results) as a PNG (1200 pixels wide, 256 colours) into dir: <prefix><page>.png. Returns the files.*/
	QStringList save_screenshots(const QString &dir, const QString &prefix = QString());

protected:
	void closeEvent(QCloseEvent *ev) override;

private:
	bool maybe_save();
	void add_recent(const QString &path);
	void update_recent_menu();
	void update_title();
	void update_browser();
	void load_settings();
	void save_settings();

	config_model *m_model = nullptr;
	config_form *m_form = nullptr;
	image_browser *m_browser = nullptr;
	run_panel *m_run = nullptr;
	results_view *m_results = nullptr;
	QTabWidget *m_tabs = nullptr;
	QMenu *m_recent_menu = nullptr;
	QLabel *m_status = nullptr;
	QAction *m_act_run = nullptr, *m_act_stop = nullptr, *m_act_check = nullptr;
	QStringList m_recent;
	QString m_browser_key;
	bool m_interactive = true;
};

} // namespace dmgui

#endif
