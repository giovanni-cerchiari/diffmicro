/*
This file is part of diffmicro.

    Diffmicro is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    Diffmicro is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Diffmicro.  If not, see <https://www.gnu.org/licenses/>.
*/

/*!
\file diffmicro_run.h
One complete run of the computation on a run context (internal API of diffmicro_core; programs use the engine,
diffmicro_engine.h).
*/

#ifndef _DIFFMICRO_RUN_H_
#define _DIFFMICRO_RUN_H_

#include "diffmicro_context.h"

/*!
Runs the computation of the configuration ctx.ui (already loaded and valid, see diffmicro_user_interface::load), with
the settings of ctx.rc (streams, '@' lines, stop flag) and the displays of ctx (GRAPH_MODE backend, live views):
reads the images, computes the spectra, writes the outputs under temporary names, writes the log and renames the
outputs (outputs_commit). Ends with "@done". Returns the exit code: 0 ok, 2 runtime error, 3 stopped; on 2 and 3 the
temporary files of the run have been removed (run_end_cleanup) and earlier results are untouched.
Every resource of the run is released when ctx is destroyed (also after an error).
Must be called from one thread; the CUDA / FFTW parts are not safe against a concurrent run in the same process
(the engine serializes the runs).
*/
int diffmicro_run(dm_context &ctx);

/*!diffmicro --check: summary of a valid configuration (loaded with ui.load): images, size, mode, averages, delays,
output files, notes (GRAPH_MODE without graph_backend or display, start 0). The first image is read (header and
pixels); a message about it goes to err.*/
void print_check_summary(diffmicro_user_interface &ui, const diffmicro_display_backend *graph_backend, std::ostream &out, std::ostream &err);

#endif
