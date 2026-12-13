# qtfigure

Qt 6 figure library, successor of the OpenCV display library `diffmicro/display_opencv/` (G. Cerchiari, 2012-2016).
It keeps the API shape of the OpenCV library (figures by name / id, `bind` of external memory, `intensity_scale`,
`setscale`, `y_flip`, `plot(scatter)`, `show`, `save_display`, `waitkeyboard`, ...), so that the GRAPH_MODE displays of
diffmicro (`diffmicro_display_opencv.cpp`) map almost line by line (table below).

The OpenCV library, the configuration window and the GRAPH_MODE windows of diffmicro were removed from the repository
in Phase 3c of the GUI plan (2026-12-14): qtfigure and diffmicro-gui replace them. The tables below keep the mapping
from the old names. The old code is in the git history, last in commit `10b2d22`, e.g.
`git show 10b2d22:diffmicro/display_opencv/figure_opencv.h`, or `git archive 10b2d22 diffmicro/display_opencv | tar -x`.

- Built on [QCustomPlot](../third_party/qcustomplot) 2.1.1 (vendored, GPL v3): colour maps for images, curves, axes,
  legend, zoom / pan, log axes, PNG / PDF export. qtfigure adds the contrast panel, ROIs, ROI list, analysis plug-ins,
  frame player, figure registry, keyboard and mouse handling of the OpenCV library, SVG export.
- Independent of diffmicro: no CUDA, FFTW, OpenCV or diffmicro header. Needs Qt 6 Widgets, PrintSupport, Svg
  (Test for the tests). Licence: GPL v3 or later, as diffmicro.
- Files: `src/qtfigure.h` (include this), `src/qtf_figure.h` (class `figure`), `src/qtf_items.h` (scatter, barplot,
  texts, ROIs), `src/qtf_panels.h` (contrast / ROI / analysis panels, frame player), `src/qtf_math.h` (ROI statistics,
  circle fit, iso-value points, histogram, percentiles; plain C++ without Qt), `src/qtf_plottables.h` (internal).
  `demo/qtfigure_demo.cpp`, `tests/` (Qt Test + numpy reference values).

## Build

Inside the diffmicro build: option `DIFFMICRO_BUILD_QTFIGURE` (default ON when Qt 6 is found). Targets `qtfigure`,
`qtfigure_demo`, `test_qtfigure` (ctest entries `qtfigure_*`). Alone (no CUDA needed):

    cmake -S qtfigure -B build_qtfigure -DCMAKE_PREFIX_PATH=<Qt 6 prefix, e.g. /data/debian/diffmicro/env>
    cmake --build build_qtfigure -j && (cd build_qtfigure && ctest)

On Linux with the micromamba env add `-DCMAKE_CXX_COMPILER=$E/bin/g++ -DCMAKE_EXE_LINKER_FLAGS="-L$E/lib -Wl,-rpath,$E/lib"`
(`E=/data/debian/diffmicro/env`), as `build.sh` does. Qt 6 comes from conda-forge (`qt6-main`, also on Windows).
The tests force the offscreen platform (`QT_QPA_PLATFORM=offscreen`, no DISPLAY): they never open a window.

Demo: `qtfigure_demo [diffmicro output folder]`; `--screenshots <dir>` renders every tab to PNG and exits (use with
`QT_QPA_PLATFORM=offscreen`); `--benchmark [side]` prints timings for a side x side image (default 4096).

## Thread model

Every function and method must be called in the GUI thread (the thread that owns the `QApplication`), with two exceptions
meant for live displays fed by a worker thread:

- `figure::notify_data_updated()`: asks the GUI thread to re-read the bound memory and redraw (queued signal; many calls
  before the redraw give one redraw). The memory must stay valid; values written while the GUI thread reads them may be
  shown half updated.
- `figure::post_image(dimx, dimy, std::vector<double>)`: hands a copy of a frame to the GUI thread, which binds it (owned by
  the figure) and redraws; the last frame wins. Gives consistent frames.

The figure must not be deleted while a worker may call these (stop the worker first). While a figure is paused (F2 or
`set_paused(true)`) these updates and the frame player wait; they are applied when the pause ends.
A program without its own Qt main loop calls `init_figure_environment()` (creates the `QApplication`) and lets the
figures live with `waitkeyboard(ms)`, as with the OpenCV library.

## API in short

```cpp
#include "qtfigure.h"
using namespace qtfigure;

figure &f = figure_by_name("power spectrum");     // created if missing; or open_figure(id), new_figure(dimx, dimy, img)
f.bind(dimx, dimy, data);                          // external memory, not copied; channels 1, 2 with bind(..., c)
f.setscale(px_size_x, px_size_y);                  // pixel (i, j) centred at (i sx, j sy)
f.intensity_scale(false, 0.0, 4095.0);             // fixed range; intensity_scale() = automatic
f.set_colormap(COLORMAP_VIRIDIS);                  // grey, jet, viridis, magma, hot, thermal, polar, spectrum
f.show();                                          // reads the memory again and redraws (refresh(): without showing)

scatter *s = new scatter;                          // figure takes ownership (as overlay lists did)
s->dimpoint = n; s->x = x; s->y = y; s->label = "lag 10";
f.plot(s);  f.set_log_x(true);  f.set_log_y(true);  f.get_axes().xlabel = "q";
text_relative *t = new text_relative; t->text = "dist = 3"; f.add_text(t);   // change t->text, then f.show()

int c = f.add_circle(cx, cy, r);  roi_stats st = f.roi_statistics(c);        // n_pixel, mean, stddev, integral
int k = f.add_contour(value);     int fit = f.fit_circle(k);                 // iso-value points, circle fit
f.register_analysis("my analysis", [](const analysis_input &in) { analysis_result r; /*...*/ return r; });
f.player()->set_stack(dimx, dimy, dimz, 1, channels);  f.player()->play();   // 3-D stack
f.save_display("figure.svg");                      // .png .jpg .bmp .pdf .svg
waitkeyboard(10);                                  // programs without their own event loop
```

Mouse (drawing mode, default): drag = circle (or the toolbar tool: rect, freehand, iso, points), Ctrl+drag = rectangle,
Shift+click = iso-value contour, Ctrl+Shift+click = manual point; drag a handle to edit a region; right/middle drag = pan,
wheel = zoom at the cursor. A left click (press and release less than 4 screen pixels apart) on a region selects it:
inside a circle, rectangle or freehand contour or within 5 pixels of its outline, within 6 pixels of a point of a
contour, point set or pinned mark; overlapping regions: the most recently created first, a repeated click at the same
place selects the next one underneath (cycles); a click on an empty place deselects. This holds for the drag tools
(circle, rect, freehand); with the iso and points tools a click keeps creating a contour / point. The selection is the
one of the ROI list (both ways). A right click (no drag) on a region opens the menu of the ROI list (fit circle for
contours / points / freehand, the `register_roi_action` actions, delete); a right drag pans. Plot mode (toolbar):
click = pinned read-out (curves: nearest data point), drag = pan, Ctrl+drag = zoom to a rectangle. Keys: + / - zoom,
F1 numbered snapshot, F2 pause / resume, Backspace / Enter remove the last / commit the manual points (Backspace never
deletes a region), Del deletes the selected region, Esc ends `waitkeyboard`. The status line shows
x, y, the pixel [i, j] and the values of all channels under the cursor.

Plot figures (no bound image: curves and bar plots only, e.g. the azimuthal-average plots of diffmicro-gui) have the
same side panel with the ROIs tab only (no Contrast tab, no Analysis tab: the analysis plug-ins work on images) and
no circle and no iso-value tool: a drag draws a rectangle (or a freehand contour, or points with the points tool);
Ctrl+drag zoom in plot mode, pinned points and manual points work as on images. Each region with an area lists, per
curve / bar plot, the data points inside (boundary included; on log axes the freehand test is made in log
coordinates, as drawn), the mean and standard deviation of their y values (population) and their x range
(`figure::roi_curve_statistics`); the panel opens on the ROIs tab when a region is drawn with the mouse. Regions added
by a program (`add_circle` on a plot, old code) are kept, listed, selectable and deletable. Binding an image makes the
figure an image figure again (all tools and tabs).

## Mapping from display_opencv

| OpenCV library (display_opencv) | qtfigure |
|---|---|
| `#include "figure_opencv.h"` | `#include "qtfigure.h"`, `using namespace qtfigure;` |
| `init_figure_enviroment()` / `close_figure_enviroment()` | `init_figure_environment()` / `close_figure_environment()` |
| `window_display_opencv *w = new window_display_opencv(name); figure.push_back(w);` | `figure &w = figure_by_name(name);` |
| `active_figure = w;` / `active_figure` | `set_active_figure(&w)` / `active_figure()` |
| `w->create_display_window(sx, sy)` | `w.create_display_window(sx, sy)` |
| `w->id = 2;` | ids are given by the registry (first free); look up with `find_figure(id)` or by name |
| `w->bind(dimx, dimy, mat, c)` | `w.bind(dimx, dimy, mat, c)` |
| `w->setscale(1, 1)` | `w.setscale(1, 1)` |
| `w->set_display_area(top_left, bottom_right)` | `w.set_display_area(top_left, bottom_right)` |
| `w->setdisplayscale(dx, dy)`, `w->zoom(zx, zy)`, `w->y_flip()` | same names |
| `w->movewindow(0.6f, 0.0f)` | `w.movewindow(0.6f, 0.0f)` |
| `w->intensity_scale(auto, min, max)` | `w.intensity_scale(auto, min, max)` |
| `w->control[ID_BUTTON_COLORMAP]->set_value(&true)` | `w.set_colormap(COLORMAP_JET)` (grey = colour map off) |
| `w->control[ID_BUTTON_YFLIP]`, `ID_BUTTON_MODE`, `ID_BUTTON_OVERLAY`, `ID_BUTTON_AUTOSCALE` | `set_y_up()`, `set_mouse_mode()`, `set_overlays_visible()`, `intensity_scale()` |
| `ID_CTRL_MINMAX_TRACKBAR` values {32, lo, mid, hi} | `w.trackbar().set(lo, hi)` (`steps` = 32 by default) |
| `w->show()` | `w.show()` (or `w.refresh()`) |
| `w->save_display("x.bmp")` | `w.save_display("x.png")` (also .svg .pdf .jpg .bmp) |
| `w->minval()`, `maxval()`, `n_channels()`, `scalex()`, `display_dimx()` ... | same names |
| `w->image[c] = ptr;` (volume_movie) | `w.bind(dimx, dimy, ptr, c)` |
| `w->overlay.push_back(ov)` (text) | `w.add_text(t)` |
| `w->erase_overlay(ov)` | `w.erase_overlay(id)` |
| `new_figure(dimx, dimy, img)`, `new_figure(dimx, dimy, nch, imgs)`, `new_figure_t` | same names (return `figure &`) |
| `open_figure(id)`, `find_figure(id)` | same (`find_figure` returns `figure *`) |
| `plot(id or fig, scatter_opencv*)`, `plot(id or fig, barplot_opencv*)` | `plot(id or fig, scatter*)`, `plot(..., barplot*)` |
| `adapt_plot_area_to_function(fig, n, x, y)` | same |
| `get_axes(fig)->xlabel = "..."` | `get_axes(fig)->xlabel = "..."` (or `f.get_axes().xlabel`) |
| `add_axes_and_legend(fig)` | automatic (axes always, legend when a curve has a label) |
| `figure_grid(n, ids)` | `figure_grid(n, ids)` (one window with a grid) |
| `delete_figure(id)`, `delete_figures()` | same |
| `volume_movie(dimx, dimy, dimz, nch, vol, ms)` | same (does not block; the figure keeps a player) |
| `scatter_opencv` (`dimpoint`, `x`, `y`, `errx`, `erry`, `marker_size`, `line_thickness`, `line_type`, `label`, `set_marker_type`) | `scatter` (same fields; `color` is a `QColor`; error bars are drawn) |
| `barplot_opencv` (`set_bar_type`, `BAR_*_OPENCV`) | `barplot` (`set_bar_type`, `BAR_*`) |
| `MARKER_*_OPENCV`, `LINE_*_OPENCV` | `MARKER_*`, `LINE_*` |
| `text_relative_opencv`, `text_absolute_opencv` (`text`, `x[2]`, `font_scale`) | `text_relative`, `text_absolute` (same fields) |
| `circle_opencv::average(...)`, `drawtext` | `f.roi_statistics(id)` / `circle_stats(...)`; label on the figure and ROI list |
| `contour_opencv` + `edit(contour_opencv_edit_parameters)` | `f.add_contour(value)` (`equipoints`), `f.add_points(pts)` |
| `circonference_fit(n, pts, x0, r)` | `circle_fit(pts, cx, cy, r)`, `f.fit_circle(id)` |
| `history_right_click_on_contour = my_function;` | `f.register_roi_action("name", fn)` (ROI list right-click menu) |
| `handle_on_matrix_callback = my_function;` | `f.set_cursor_callback(fn)` |
| `snapshot_folder`, `snapshot_sequential_number` | same (+ `snapshot_format`, default "png") |
| `waitkeyboard(ms)`, `refresh = refresh_exit;` | same |
| `analysis_opencv` subclass with `run()` / `get_value()` | `f.register_analysis(name, fn)`; built-ins `register_builtin_analyses(f)` |
| `GetDesktopResolution` sizing | Qt screen geometry |

Example, the power-spectrum window of `diffmicro_display_opencv.cpp`:

```cpp
// OpenCV                                                   // qtfigure
pw_window = new window_display_opencv("power spectrum");   figure &pw = figure_by_name("power spectrum");
active_figure = pw_window;                                  set_active_figure(&pw);
active_figure->create_display_window(sidew, sidew);        pw.create_display_window(sidew, sidew);
active_figure->bind(dimx, dimy/2, display_pw_mat);         pw.bind(dimx, dimy/2, display_pw_mat);
active_figure->setscale(1, 1);                             pw.setscale(1, 1);
active_figure->set_display_area(top_left, bottom_right);   pw.set_display_area(top_left, bottom_right);
active_figure->movewindow(0.4f, 0.0f);                     pw.movewindow(0.4f, 0.0f);
pw_dist_text = new text_relative_opencv;                    pw_dist_text = new text_relative;
pw_dist_text->x[0] = 0.2; pw_dist_text->x[1] = 0.1;        pw_dist_text->x[0] = 0.2; pw_dist_text->x[1] = 0.1;
active_figure->overlay.push_back(pw_dist_text);            pw.add_text(pw_dist_text);
figure.push_back(active_figure);                           // (registry)
...                                                         ...
pw_dist_text->text = sstr.str(); pw_window->show();        pw_dist_text->text = sstr.str(); pw.show();
```

## Feature parity with display_opencv

Status: **done**, **partial** (what differs), **not done** (why), **replaced** (the old feature was removed in Phase 3c and
the right column is its successor). Inventory made from all files of `display_opencv/` and `diffmicro_display_opencv.cpp`;
every row of the parity table of the GUI plan is covered. Since Phase 3c the whole OpenCV library is **replaced**: every
"done" / "partial" row below is the successor of a feature that no longer exists in the repository; the left column
names the old code (commit `10b2d22`).

| Feature (OpenCV file) | Status | qtfigure |
|---|---|---|
| Image bound to external double memory, no copy, redraw on `show()` (window_display_opencv) | done | `bind`, `show` / `refresh`; QCPColorMap keeps its own copy for drawing |
| 1, 2, 3 channels: colour map; ch 1 colour weighted by ch 0; RGB (window_display_opencv::show) | done | channel order R, G, B (OpenCV showed channel 0 as blue, BGR) |
| Per-channel ranges when the colour map is on (min_max_images) | partial | one common range for all channels |
| Zoom (wheel at the cursor), pan (right drag), `zoom()` (mouse_opencv, window_display_opencv) | done | also middle drag, plot-mode drag, + / - keys |
| Display area, display scale, physical scale x / y, y-flip | done | `setscale` = pixel size (see "Differences") |
| Move / resize window (`movewindow`, `create_display_window`) | done | |
| Auto scale / fixed min-max (ID_BUTTON_AUTOSCALE, `intensity_scale`) | done | fixed min/max are really used (were overwritten by the trackbar) |
| Min-max trackbar: min, middle (shift), max handles, steps (minmax_trackbar_opencv) | done | `range_slider` + `minmax_trackbar_state`, same rules |
| Histogram-based percentiles | done (new) | contrast panel, histogram of the data with the current range |
| Colour map toggle, cv::COLORMAP_JET (ID_BUTTON_COLORMAP) | done | 8 maps, colour bar |
| Contour plot button (ID_BUTTON_CONTOUR) | not done | declared in the OpenCV library but never implemented; iso-value contours exist (Shift+click) |
| Drawings shown / hidden (ID_BUTTON_OVERLAY) | done | hides regions, marks and texts (curves stay) |
| Mouse modes drawing / plot (ID_BUTTON_MODE) | done | toolbar "plot mode" |
| Value under the cursor, all channels (mouse_opencv::draw) | done | status line (was drawn next to the cursor) |
| `handle_on_matrix_callback` (user function on mouse position), paused by F2 | done | `set_cursor_callback` |
| Active figure = figure under the mouse | done | on mouse enter / click |
| Circle ROI by drag, radius line and value (circle_opencv) | done | editable: drag centre / rim handle; image figures only (not offered on plot figures) |
| Circle statistics: n, mean, std dev, integral (circle_opencv::average, drawtext) | done | bit-identical to `average()` (test); std dev 0 instead of NaN for a constant region |
| Rectangle ROI by Ctrl+drag, diagonal and sizes (rectangle_opencv) | done | + statistics (the OpenCV rectangle had none) |
| Freehand contour ROI | done (new) | toolbar "freehand"; statistics |
| Iso-value contour at the clicked value, Shift+click (contour_opencv::edit, equipoints) | done | same deviation estimate (`equipoints_estimate_deviation`) |
| Manual points: Ctrl+Shift+click, Backspace, Enter (mouse_opencv, keyboard_opencv) | done | also with the "points" tool |
| Zoom to rectangle in plot mode (Ctrl+drag, mouse_opencv::on_release) | done | |
| Click to pin a point (plan) | done (new) | plot mode; curves: nearest data point |
| Overlay selection colours (overlay_opencv::select) | done | selected region magenta with handles; selected by a click inside / on the outline |
| History window: list, value per overlay, click deletes (window_history_opencv) | done | ROI list panel with statistics; delete by button / Del / right-click menu (a plain click no longer deletes); list and figure selection kept in sync; a click on a region in the figure selects it (repeated click: the next one underneath), a right click on it opens the list menu; plot figures list curve statistics per region |
| Right click on a contour: circle fit (history_right_click_on_contour_fit_a_circle, circonference_fit) | done | "fit circle" button and menu (ROI list, or right click on the region in the figure), on contours, points and freehand; algorithm ported |
| Replaceable right-click function (`history_right_click_on_contour`) | done | `register_roi_action` |
| Keys + / - (window size x 1.1 / 0.9) (keyboard_opencv) | partial | zoom the view x 1.25 (the window is resized by the window manager) |
| F1 numbered snapshot `snapshotNNN.bmp` in `snapshot_folder` | done | PNG by default (`snapshot_format`), export dialog PNG / SVG / PDF / JPG / BMP |
| F2 pause / resume of the live callback | done | also pauses live updates and the frame player |
| `waitkeyboard(delay)` and `refresh` functions | done | same semantics (loop until refresh returns ESC) |
| Several figures, figure list, find / open / delete (figure_opencv) | done | registry by name and id |
| `figure_grid(n, ids)` (tiled windows on the desktop) | done | one window with a grid, same row / column rule |
| `new_figure` (1 and n channels), `new_figure_t` (convert_figure.h) | done | |
| Scatter plot: markers, line, thickness, label (scatter_opencv) | done | QCPCurve, drawn in array order |
| errx / erry of scatter (declared, never drawn) | done (new) | error bars |
| Axes with ticks, x / y labels (axes_opencv, num_axis) | done | QCustomPlot axes and tickers (not the num_axis rule) |
| Legend of scatters, bars and contours (legend_opencv) | partial | curves and bars; contours are listed in the ROI list |
| Bar plot with variable widths (barplot_opencv) | done | `bar_plottable` |
| Marker styles circle / rectangle / cross / triangle / diamond (marker_draw_opencv) | done | |
| Bar styles solid / edge / solid+edge / top line (marker_draw_opencv) | done | |
| Text overlays, relative and absolute (text_relative_opencv, text_absolute_opencv) | done | `thickness` ignored (font weight) |
| `adapt_plot_area_to_function` | partial | 5 % margins (the OpenCV margins made room for its own axes) |
| Log axes | done (new) | `set_log_x`, `set_log_y` |
| volume_movie: play a 3-D stack | done | frame player: slider, play / pause, frame rate, loop; non blocking; frames from memory or loaded on demand |
| analysis_opencv (integrator, averager, angular averager: declared, not written) | done | plug-in hook + built-ins averager, integrator, angular average, histogram |
| Buttons, trackbars, text box widgets drawn with OpenCV (button_opencv, trackbar_opencv, single_value_trackbar, textbox_opencv, control_opencv, window_control_opencv) | done | replaced by Qt widgets (toolbar, contrast panel); no own widget classes |
| Configuration window (configure_gui_opencv, diffmicro_config_window, diffmicro_io_initialization / _allsetted; opened by `diffmicro` without a file, `--gui`, `start 0`) | replaced (outside qtfigure) | `diffmicro-gui [user.txt]` (`gui/`): configuration form with every field of the window (input folder, valid-image file, first / last image, maximum delay, number of averages, maximum frequency, output folder and files, mode, hardware, threads, memory, GRAPH_MODE, start; the window's "time file" / "time step" were already ignored by the loader), validation messages of diffmicro, image browser, runs, results. `diffmicro` without a file, with `--gui` or with `start 0` now prints a message naming diffmicro-gui and exits with code 1 |
| GRAPH_MODE displays of diffmicro (read image + histogram, power spectrum + "dist", execution map, radial LUT, azimuthal average, average counter, image means) | replaced (diffmicro-gui, runs in its own process) | the Live page of `diffmicro-gui` (`gui/src/dmgui_inprocess.*`, execution model (b)): the same eight views fed during the run through `post_image` / `notify_data_updated` from the engine's live hooks (`diffmicro/diffmicro_live.h`); the lag is in the view title instead of the "dist = " text. `GRAPH_MODE 1` brings the Live page to the front when such a run starts. The command-line program, and diffmicro-gui's separate-process and remote runs, show no graphs: `GRAPH_MODE 1` gives a warning and the run proceeds (as the OpenCV build did without a display) |
| prova_opencv.cpp test program | replaced | `qtfigure_demo` |

## Differences from the OpenCV library (deliberate)

- `setscale(sx, sy)` is the physical size of one pixel everywhere: pixel (i, j) is centred at (i sx, j sy) and covers
  [i - 1/2, i + 1/2) sx. The OpenCV code treated the scale as pixels per unit in the display, the mouse and `average()`
  (index = scale x coordinate) but as the size of a pixel in `new_figure` / `set_display_area` (extent = dimx x scale),
  so a scale other than 1 was inconsistent; diffmicro always used scale 1, where both agree.
- ROI statistics: the pixel rule of `circle_opencv::average` (centre inside, boundary included, row-major incremental
  mean) is kept exactly; with scale 1 the results are bit-identical (test `roi_old_rule_bitwise`, 2000 random circles).
  Rectangles and freehand contours use the same rule (centre inside or on the boundary).
- Iso-value contour points are placed at the pixel centres; `contour_opencv::edit` put them at (index + 0.5) scale,
  half a pixel off the frame of `average()`, which shifted fitted circles by half a pixel.
- `intensity_scale(false, min, max)` uses min and max (the OpenCV version replaced them with 0..4096 trackbar steps).
- The Enter key of `waitkeyboard` also took an F1 snapshot (missing `break`); here Enter only commits the points.
- `volume_movie` does not block and does not delete its figure.
- 2- and 3-channel images map channels 0, 1, 2 to red, green, blue.

## Performance (4096 x 4096 doubles, offscreen, this machine; `qtfigure_demo --benchmark`)

| step | time |
|---|---|
| replot (zoom, pan, whole image or zoomed in) | 0.8-2.5 ms |
| contrast change (trackbar, recolour 16 M pixels) | 14-16 ms |
| colour map change | 12-14 ms |
| `refresh()` with new data (copy into the colour map, min / max, colours, histogram) | 90-94 ms |
| percentile scale (histogram of 16 M values) | 53-55 ms |
| first bind + refresh | 109-126 ms |
| statistics of a circle of radius 500 (785 349 pixels) | 4-5 ms |

QCustomPlot's own `QCPColorMap::draw` mirrored the whole 64 MB colour image at every replot when the y axis is
reversed (images: row 0 at the top): 14-29 ms per replot. `colour_map_plottable` (a QCPColorMap) draws with a painter
transform instead. A `refresh()` is mostly the copy into QCPColorMapData (one `setCell` call per pixel) and the passes
over the data (min / max, histogram of the contrast panel). Drawing the bound memory directly as a QImage (as done for
RGB images) would remove the copy and the 128 MB double copy of a 4k frame, if live 4k updates need it.
