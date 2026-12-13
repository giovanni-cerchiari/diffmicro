/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_results.h: the results viewer. Reads the output files of a run with the diffmicro_format readers
(dmf_outputs.h) and shows them in qtfigure figures: azimuthal averages versus lag for chosen q and versus q for
chosen lags (log axes), spectra as images with a frame player over the lags (each file read when shown), image means
(DC convention, see dmf_outputs.h), time sequence and log. Files under construction (.part) are not read.

q axis. Column k of <name>_dinamics.mat (k = 0 .. dimr-1) is the azimuthal average over the wavevectors whose modulus,
in FFT index units, lies in [k - 1/2, k + 1/2) (cpp-routine/angular_integ.h: each pixel (kx, ky) of the folded
quarter spectrum is shared between the rings round(|k|) - 1, round(|k|), round(|k|) + 1 by sub-pixel areas;
angular_avg.cpp folds +kx and -kx of the half-plane spectrum, radial_storage_lut.cpp keeps |k| < frequency_max). An
FFT index k of an N x N image with pixels of size dx in the sample plane is the wavevector
    q_k = 2 pi k / (N dx),   dx = camera pixel size / magnification,
so bin k is q_k = 2 pi k M / (N p) (p in micrometres -> q in rad/um). The default axis is the bin index k; with a pixel
size and a magnification given in the Azimuthal averages tab (GUI-only, remembered per results folder, not in user.txt)
the axis is q_k. N is image_size of the log (azimuthal averages exist for square images only).
*/
#ifndef DMGUI_RESULTS_H
#define DMGUI_RESULTS_H

#include "diffmicro_format.h"

#include <QMap>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <vector>

class QComboBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QCheckBox;
class QTabWidget;
class QTableWidget;

namespace qtfigure { class figure; }

namespace dmgui {

/*!The output files of one configuration in a folder (<folder><base>_...).*/
struct results_set
{
	QString folder, base;
	QString azimuthal, means, time_sequence, log;
	/*!lag -> spectrum file*/
	QMap<int, QString> spectra;
	/*!.part / _partial.tmp files of this base (left by a run in progress or killed)*/
	QStringList incomplete;
	bool empty() const { return azimuthal.isEmpty() && means.isEmpty() && time_sequence.isEmpty() && log.isEmpty() && spectra.isEmpty(); }
};

/*!Output base names found in a folder (from the names of the output files), sorted.*/
QStringList find_result_bases(const QString &folder);
/*!The files of base in folder.*/
results_set scan_results(const QString &folder, const QString &base);

class results_view : public QWidget
{
	Q_OBJECT
public:
	explicit results_view(QWidget *parent = nullptr);

	/*!Opens a folder; base "" = the first base found. false if nothing found (message in info_text()).*/
	bool open(const QString &folder, const QString &base = QString());
	/*!Reads the files again.*/
	void reload();
	const results_set &files() const { return m_set; }
	QString info_text() const;

	// data as read by the dmf readers
	const dmf::matrix &azimuthal() const { return m_azh; }
	const std::vector<double> &means() const { return m_means; }
	const std::vector<dmf::log_entry> &log() const { return m_log; }
	const std::vector<dmf::time_sequence_entry> &time_sequence() const { return m_tseq; }

	/*!q bins (columns) and lags (rows) drawn; setting them redraws*/
	const QList<int> &selected_q() const { return m_sel_q; }
	const QList<int> &selected_lags() const { return m_sel_lag; }
	void set_selected_q(const QList<int> &q);
	void set_selected_lags(const QList<int> &lags);
	/*!adds the q bin / lag nearest to x (what a double click on the other plot does)*/
	void toggle_q_near(double q);
	void toggle_lag_near(double lag);

	/*!spectrum shown: index in files().spectra (frame of the player); its values as bound (log10 or linear)*/
	void show_spectrum(int index);
	int spectrum_lag() const { return m_spec_lag; }
	const dmf::matrix &spectrum() const { return m_spec; }
	const std::vector<double> &spectrum_display() const { return m_spec_disp; }
	void set_spectrum_log(bool on);
	/*!image means shown as mean intensities (value * 65536 / sqrt(Npix)); needs the image size of the log*/
	bool set_means_as_intensity(bool on);

	/*!q axis in physical units (see the file comment): camera pixel size p (micrometres) and magnification M, both > 0,
	saved for the folder of the results (positive values are kept also with on false, or when the other one is missing).
	false (bin index) if p or M is not known and positive, or the image side N is unknown. on false: the bin index.*/
	bool set_q_physical(bool on, double pixel_size_um = 0, double magnification = 0);
	bool q_physical() const { return m_q_phys; }
	/*!image side N (pixels) used for q, 0 if unknown*/
	int image_side() const { return m_side; }
	/*!q of bin k: 2 pi k M / (N p) with the physical axis, else k*/
	double q_of_bin(int k) const;
	/*!rad/um per bin with the physical axis, 0 otherwise*/
	double q_step() const;
	/*!text of the q axis panel (formula and step)*/
	QString q_axis_text() const;

	qtfigure::figure *fig_vs_lag() const { return m_vs_lag; }
	qtfigure::figure *fig_vs_q() const { return m_vs_q; }
	qtfigure::figure *fig_spectrum() const { return m_spec_fig; }
	qtfigure::figure *fig_means() const { return m_means_fig; }
	QTabWidget *tabs() const { return m_tabs; }

	bool eventFilter(QObject *obj, QEvent *ev) override;

private:
	void clear_views();
	void fill_lists();
	void draw_vs_lag();
	void draw_vs_q();
	void draw_means();
	void fill_tables();
	void sync_list(QListWidget *list, const QList<int> &sel);
	void load_q_settings();
	void save_q_settings();
	void update_q_panel();
	QString q_label(int k) const;

	results_set m_set;
	QString m_error;
	dmf::matrix m_azh;
	bool m_azh_ok = false;
	std::vector<double> m_means;
	std::vector<dmf::log_entry> m_log;
	std::vector<dmf::time_sequence_entry> m_tseq;
	QList<int> m_sel_q, m_sel_lag;
	dmf::matrix m_spec;
	std::vector<double> m_spec_disp;
	int m_spec_lag = -1;
	bool m_spec_log = true;
	bool m_means_intensity = false;
	double m_npix = 0;
	int m_side = 0;
	bool m_q_phys = false;
	double m_pixel_um = 0, m_magnification = 0;
	bool m_updating = false;

	QLineEdit *m_folder = nullptr;
	QComboBox *m_base = nullptr;
	QLabel *m_info = nullptr;
	QTabWidget *m_tabs = nullptr;
	QListWidget *m_q_list = nullptr, *m_lag_list = nullptr;
	QCheckBox *m_logx_lag = nullptr, *m_logy_lag = nullptr, *m_logx_q = nullptr, *m_logy_q = nullptr;
	QCheckBox *m_spec_log_box = nullptr, *m_means_int_box = nullptr;
	QCheckBox *m_q_phys_box = nullptr;
	QLineEdit *m_pixel_edit = nullptr, *m_mag_edit = nullptr;
	QLabel *m_q_info = nullptr;
	QLabel *m_spec_info = nullptr, *m_means_info = nullptr;
	qtfigure::figure *m_vs_lag = nullptr, *m_vs_q = nullptr, *m_spec_fig = nullptr, *m_means_fig = nullptr;
	QTableWidget *m_tseq_table = nullptr, *m_log_table = nullptr;
};

} // namespace dmgui

#endif
