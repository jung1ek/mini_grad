use pyo3::prelude::*;
use numpy::{PyReadonlyArray1, PyArray1, IntoPyArray};
use rayon::prelude::*;

const PAR_THRESHOLD: usize = 65536;

fn gen_stride(shape: &[usize]) -> Vec<usize>{
    let ndim = shape.len();
    if ndim == 0 { return vec![]; }
    let mut stride = vec![1; ndim];
    for i in (0..ndim-1).rev() {
        stride[i] = stride[i+1] * shape[i+1];
    }
    stride
}

fn unary_op<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f32>,
    stride: Vec<usize>,
    out_shape: Vec<usize>,
    op: fn(f32) -> f32,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let flat_shape = out_shape.iter().product();
    let x = x.as_slice()?;

    let mut ret = vec![0.; flat_shape];

    let flat_stride = gen_stride(&out_shape);
    if stride == flat_stride {
        // contiguous fast path
        if flat_shape >= PAR_THRESHOLD {
            ret.par_iter_mut().enumerate().for_each(|(i, r)| *r = op(x[i]));
        } else {
            for i in 0..flat_shape { ret[i] = op(x[i]); }
        }
        return Ok(ret.into_pyarray(py));
    }

    let ndim = out_shape.len();
    if flat_shape >= PAR_THRESHOLD {
        ret.par_iter_mut().enumerate().for_each(|(i, r)| {
            let mut x_idx = 0;
            for k in 0..ndim {
                let idx = (i / flat_stride[k]) % out_shape[k];
                x_idx += idx * stride[k];
            }
            *r = op(x[x_idx]);
        });
    } else {
        for i in 0..flat_shape {
            let mut x_idx = 0;
            for k in 0..ndim {
                let idx = (i / flat_stride[k]) % out_shape[k];
                x_idx += idx * stride[k];
            }
            ret[i] = op(x[x_idx]);
        }
    }
    Ok(ret.into_pyarray(py))
}

#[pyfunction]
pub fn sign<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    unary_op(py, x, stride, out_shape, |v| {
        if v == 0.0 { 0.0 } else { v.signum() }
    })
}

#[pyfunction]
pub fn log<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    unary_op(py, x, stride, out_shape, |v| v.ln())
}

#[pyfunction]
pub fn exp<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    unary_op(py, x, stride, out_shape, |v| v.exp())
}

#[pyfunction]
pub fn relu<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    unary_op(py, x, stride, out_shape, |v| v.max(0.0))
}

#[pyfunction]
pub fn neg<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    unary_op(py, x, stride, out_shape, |v| -v)
}

#[pyfunction]
pub fn reciprocal<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    unary_op(py, x, stride, out_shape, |v| 1.0 / v)
}
