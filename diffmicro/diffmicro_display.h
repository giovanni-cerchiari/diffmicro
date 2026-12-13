/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com

date: 2016
*/
/*
Copyright: Mojtaba Norouzisadeh, Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
e-mail: norouzi.mojtaba.sade@gmail.com

update: 05/2020 - 09/2020
implemented with opencv v 3.0
*/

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

#ifndef _DIFFMICRO_DISPLAY_H_
#define _DIFFMICRO_DISPLAY_H_

/*!
Rate control of the live views of a run (ctx.live, diffmicro_live.h): the intermediate results that the GRAPH_MODE
windows of earlier versions showed. Those windows (the OpenCV backend of the command-line program, display_opencv/)
were removed in Phase 3c of the GUI plan (last commit containing them: 10b2d22); diffmicro-gui
shows the same views live (Live page) for runs in its own process.
*/

#include "global_define.h"

struct dm_context;

//--------------------------------------------------------------------------------------------------
// Live views (ctx.live, diffmicro_live.h): rate control. A call site asks live_due() before it prepares and delivers
// the data of a hook, so that nothing is copied for a hook that is not due.

/*!kinds of rate-limited live hooks*/
enum live_kind { LIVE_IMAGE = 0, LIVE_EXECUTION_MAP = 1, LIVE_SPECTRUM = 2, LIVE_AZIMUTHAL = 3 };
/*!true if a live observer is set and the hook kind is due (at most one call per ctx.live_settings.interval_ms);
last: the final value of a stage, always due (if an observer is set). Marks the hook as delivered when true.*/
bool live_due(dm_context &ctx, live_kind kind, bool last);

#endif
