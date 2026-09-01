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

fn binary_op<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f32>,
    y: PyReadonlyArray1<'py, f32>,
    x_stride: Vec<usize>,
    y_stride: Vec<usize>,
    out_shape: Vec<usize>,
    op: fn(f32, f32) -> f32,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let flat_shape: usize = out_shape.iter().product();
    let ndim = out_shape.len();
    let x = x.as_slice()?;
    let y = y.as_slice()?;

    let mut ret = vec![0.; flat_shape];

    let cs = gen_stride(&out_shape);
    if x_stride == cs && y_stride == cs {
        // contiguous fast path
        if flat_shape >= PAR_THRESHOLD {
            ret.par_iter_mut().enumerate().for_each(|(i, r)| *r = op(x[i], y[i]));
        } else {
            for i in 0..flat_shape { ret[i] = op(x[i], y[i]); }
        }
        return Ok(ret.into_pyarray(py));
    }

    let flat_stride = cs;
    if flat_shape >= PAR_THRESHOLD {
        ret.par_iter_mut().enumerate().for_each(|(i, r)| {
            let mut x_idx = 0;
            let mut y_idx = 0;
            for j in 0..ndim {
                let idx = (i / flat_stride[j]) % out_shape[j];
                x_idx += idx * x_stride[j];
                y_idx += idx * y_stride[j];
            }
            *r = op(x[x_idx], y[y_idx]);
        });
    } else {
        for i in 0..flat_shape {
            let mut x_idx = 0;
            let mut y_idx = 0;
            for j in 0..ndim {
                let idx = (i / flat_stride[j]) % out_shape[j];
                x_idx += idx * x_stride[j];
                y_idx += idx * y_stride[j];
            }
            ret[i] = op(x[x_idx], y[y_idx]);
        }
    }
    Ok(ret.into_pyarray(py))
}

#[pyfunction]
pub fn add<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, y: PyReadonlyArray1<'py, f32>, x_stride: Vec<usize>, y_stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    binary_op(py, x, y, x_stride, y_stride, out_shape, |a, b| a + b)
}

#[pyfunction]
pub fn mul<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, y: PyReadonlyArray1<'py, f32>, x_stride: Vec<usize>, y_stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    binary_op(py, x, y, x_stride, y_stride, out_shape, |a, b| a * b)
}

#[pyfunction]
pub fn div<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, y: PyReadonlyArray1<'py, f32>, x_stride: Vec<usize>, y_stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    binary_op(py, x, y, x_stride, y_stride, out_shape, |a, b| a / b)
}

#[pyfunction]
pub fn sub<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, y: PyReadonlyArray1<'py, f32>, x_stride: Vec<usize>, y_stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    binary_op(py, x, y, x_stride, y_stride, out_shape, |a, b| a - b)
}

#[pyfunction]
pub fn pow<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, y: PyReadonlyArray1<'py, f32>, x_stride: Vec<usize>, y_stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    binary_op(py, x, y, x_stride, y_stride, out_shape, |a, b| a.powf(b))
}

#[pyfunction]
pub fn cmpeq<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, y: PyReadonlyArray1<'py, f32>, x_stride: Vec<usize>, y_stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    binary_op(py, x, y, x_stride, y_stride, out_shape, |a, b| if a == b { 1.0 } else { 0.0 })
}
