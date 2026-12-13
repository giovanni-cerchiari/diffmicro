/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 08/2016
*/

/*
Copyright: Mojtaba Norouzisadeh, Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
e-mail: norouzi.mojtaba.sade@gmail.com

update: 05/2020 - 09/2020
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


/*
Rate control of the live views (diffmicro_display.h).
*/

#include "stdafx.h"
#include "diffmicro_display.h"
#include "diffmicro_context.h"

#include <chrono>

bool live_due(dm_context &ctx, live_kind kind, bool last)
{
	if (nullptr == ctx.live) return false;
	const std::int64_t now = (std::int64_t)(std::chrono::duration_cast<std::chrono::milliseconds>(
		std::chrono::steady_clock::now().time_since_epoch()).count());
	std::int64_t &prev = ctx.live_last_ms[kind];
	if ((false == last) && (0 <= prev) && (now - prev < (std::int64_t)(ctx.live_settings.interval_ms))) return false;
	prev = now;
	return true;
}
