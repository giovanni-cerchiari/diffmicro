/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 8/2011
updated: 6/2020
*/
/*!
This functions are written for diffmicro.exe application.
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

#include "stdafx.h"
#include "angular_avg.h"


void power_spectra_to_azhavg_init(azhavg_workspace &ws, INDEX nth, INDEX _dimside, INDEX &_dimr)
{
	INDEX i;

	power_spectra_to_azhavg_free(ws);
	ws.dimside = _dimside;
	ws.dim = ws.dimside * ws.dimside;

	ws.nth = nth;

	ws.th_arg = new azhavg_workspace::th_arg_st[ws.nth];

	for(i=0; i< ws.nth; ++i)
		{
			ws.th_arg[i].tmp_mat = new STORE_REAL[ws.dim];
			ws.th_arg[i].ang_int = new angular_integrator<MY_REAL, STORE_REAL>;
		}

	ws.th_arg[0].ang_int->init(ws.dimside);
	for(i=1; i< ws.nth; ++i)	*(ws.th_arg[i].ang_int) = *(ws.th_arg[0].ang_int);

	ws.dimr = ws.th_arg[0].ang_int->dimr();
	_dimr = ws.dimr;

}

angular_integrator<MY_REAL, STORE_REAL>* power_spectra_to_azhavg_integrator(azhavg_workspace &ws)
{
	if (NULL == ws.th_arg) return NULL;
	return ws.th_arg[0].ang_int;
}

void power_spectra_to_azhavg_free(azhavg_workspace &ws)
{
 INDEX i;

	if (NULL == ws.th_arg) return;
	for(i=0; i<ws.nth; ++i)
		{
			delete[] ws.th_arg[i].tmp_mat;
			delete ws.th_arg[i].ang_int;
		}
	delete[] ws.th_arg;
	ws.th_arg = NULL;
	ws.nth = 0;
}

azhavg_workspace::~azhavg_workspace()
{
	power_spectra_to_azhavg_free(*this);
}

void power_spectrum_to_azhavg(STORE_REAL *pw, MY_REAL *azh_avg, STORE_REAL *mat, angular_integrator<MY_REAL, STORE_REAL> *ang_int)
{
	//---------------------------------------------------------------------------
	// declaration
	INDEX i, j;
	INDEX dims = ang_int->dimside();
	INDEX dims_b_2 = dims * 2;
	INDEX dimrad = ang_int->dimr();
	STORE_REAL *row_mat, *row_pw;
	STORE_REAL zp5 = 0.5;
	MY_REAL *wr = ang_int->wr();

	//----------------------------------------------------------------------------
	// reducing half power spectrum to one quarter power spectrum
	for (j = 0; j<dims; ++j)
	{
		row_pw = &(pw[j * dims_b_2]);
		row_mat = &(mat[j * dims]);
		row_mat[0] = row_pw[0];
		for (i = 1; i<dims; ++i) row_mat[i] = zp5 * (row_pw[i] + row_pw[dims_b_2 - i]);
	}

	//--------------------------------------------------------------------------
	// angular integral and division to obtain the average 
	ang_int->operator()(mat, azh_avg);
	for (i = 0; i < dimrad; ++i)
	{
		azh_avg[i] = azh_avg[i] / wr[i];
	}
}

void power_spectra_to_azhavg(azhavg_workspace &ws, INDEX npw, STORE_REAL* pw, MY_REAL* azh_avgs)
{
	// declaration
	INDEX ind_cycle,j,jj;
	const INDEX angavg_nth = ws.nth;
	const INDEX dimr = ws.dimr;
	azhavg_workspace::th_arg_st *th_arg = ws.th_arg;
	INDEX cycle = (INDEX)(std::div((int)(npw),(int)(angavg_nth)).quot);
	INDEX dim_b_2 = ws.dim * 2;
	std::thread** th;
	th = new std::thread * [angavg_nth];
		//----------------------------------------------------------------------
	// threads ititialization


	for(ind_cycle = 0; ind_cycle < cycle; ++ind_cycle)
		{
			for(j=0; j< angavg_nth; ++j)
				{
					jj = j + ind_cycle * angavg_nth;
					
					th[j] = new std::thread(power_spectrum_to_azhavg, &(pw[jj * dim_b_2]), &(azh_avgs[jj * dimr]),
						th_arg[j].tmp_mat, th_arg[j].ang_int);
				}
			// wait
			for(j=0; j< angavg_nth; ++j) { th[j]->join(); delete th[j]; }
		}

	//----------------------------------------------------------
	// out of threads elements
	for(j=cycle* angavg_nth; j<npw; ++j)
		{
			power_spectrum_to_azhavg(&(pw[j * dim_b_2]), &(azh_avgs[j * dimr]),
				th_arg[0].tmp_mat, th_arg[0].ang_int);
		}

	delete[] th;
}
