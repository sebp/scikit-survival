# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
cimport cython
from libc cimport math

import numpy as np
cimport numpy as cnp

cnp.import_array()


cdef cnp.ndarray _exp_prediction(cnp.npy_double[:] y_pred, const cnp.npy_double[:] sample_weight):
    return np.exp(y_pred, out=np.zeros(y_pred.shape[0]), where=np.asarray(sample_weight) > 0)


@cython.wraparound(False)
@cython.cdivision(True)
@cython.boundscheck(False)
def coxph_negative_gradient(cnp.npy_uint8[:] event,
                            cnp.npy_double[:] time,
                            cnp.npy_double[:] y_pred,
                            const cnp.npy_double[:] sample_weight):
    cdef cnp.npy_double s
    cdef int i
    cdef int j
    cdef cnp.npy_intp n_samples = event.shape[0]

    cdef cnp.ndarray[cnp.npy_double, ndim=1] gradient = cnp.PyArray_EMPTY(1, &n_samples, cnp.NPY_DOUBLE, 0)
    cdef cnp.npy_double[:] exp_tsj = cnp.PyArray_ZEROS(1, &n_samples, cnp.NPY_DOUBLE, 0)

    cdef cnp.npy_double[:] exp_pred = _exp_prediction(y_pred, sample_weight)
    cdef cnp.npy_double[:] risk_score = np.multiply(sample_weight, exp_pred)
    with nogil:
        for i in range(n_samples):
            for j in range(n_samples):
                if time[j] >= time[i]:
                    exp_tsj[i] += risk_score[j]

        for i in range(n_samples):
            if sample_weight[i] == 0:
                gradient[i] = 0
                continue
            s = 0
            for j in range(n_samples):
                if event[j] and sample_weight[j] > 0 and time[i] >= time[j]:
                    s += sample_weight[j] * exp_pred[i] / exp_tsj[j]
            gradient[i] = event[i] - s

    return gradient


@cython.wraparound(False)
@cython.cdivision(True)
@cython.boundscheck(False)
def coxph_loss(cnp.npy_uint8[:] event,
               cnp.npy_double[:] time,
               cnp.npy_double[:] y_pred,
               const cnp.npy_double[:] sample_weight):
    cdef cnp.npy_intp n_samples = event.shape[0]
    cdef cnp.npy_double at_risk
    cdef cnp.npy_double loss = 0
    cdef cnp.npy_double[:] risk_score = np.multiply(sample_weight, _exp_prediction(y_pred, sample_weight))

    with nogil:
        for i in range(n_samples):
            if not event[i] or sample_weight[i] == 0:
                continue
            at_risk = 0
            for j in range(n_samples):
                if time[j] >= time[i]:
                    at_risk += risk_score[j]
            loss += sample_weight[i] * (y_pred[i] - math.log(at_risk))

    return - loss
