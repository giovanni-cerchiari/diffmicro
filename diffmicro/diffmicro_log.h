/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 8/2011

*/
/*
Copyright: Mojtaba Norouzisadeh, Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
e-mail: norouzi.mojtaba.sade@gmail.com

date: 05/2020 - 09/2020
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
fuctions for diffmicro.exe application
*/

#ifndef _DIFFMICRO_TIME_H_
#define _DIFFMICRO_TIME_H_

#include <iostream>
#include <iomanip>
#include "stopwatch.h"
#include "diffmicro_io.h"
#include "correlation.h"


// The timers and counters of the log (time_reading_from_disk, ..., n_computed_fft, ..., execution_map) are members of
// dm_context (diffmicro_context.h).

/*!This function must be called at the beginning of the program to initialize the log enviroment of diffmicro.*/
void init_log(dm_context &ctx, INDEX dimtime);
/*This function prints the log of the execution on a output stream.*/
void print_log(dm_context &ctx, std::ostream &out, INDEX &dimy, INDEX &dimx);
/*!This function must be called at the beginning of the program to free the memory of the log enviroment of diffmicro.*/
void close_log(dm_context &ctx);

#endif
