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

#ifndef _DIFFMICRO_DISPLAY_OPENCV_H_
#define _DIFFMICRO_DISPLAY_OPENCV_H_

#include "diffmicro_display.h"

/*!The OpenCV GRAPH_MODE displays (backend of diffmicro_display.h), for the runs of the command-line program
(executable built with DIFFMICRO_WITH_OPENCV_GUI only). The windows and their data are state of this program,
not of the run (one GRAPH_MODE run per process).*/
const diffmicro_display_backend *diffmicro_display_opencv_backend();

#endif
