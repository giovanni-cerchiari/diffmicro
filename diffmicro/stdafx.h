// stdafx.h : include file for standard system include files,
// or project specific include files that are used frequently, but
// are changed infrequently
//

#pragma once

#ifdef _WIN32
#include "targetver.h"
#include <tchar.h>
#endif

#include <stdio.h>
#include <cstdint>
/*! Directory separator of the host operating system */
#ifdef _WIN32
#define DIFFMICRO_PATH_SEP '\\'
#else
#define DIFFMICRO_PATH_SEP '/'
#endif



// TODO: reference additional headers your program requires here
