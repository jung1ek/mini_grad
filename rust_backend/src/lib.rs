use pyo3::prelude::*;
use numpy::{PyReadonlyArray1, PyArray1, IntoPyArray};
use rayon::prelude::*;

mod binary_op;
mod reduce_op;
mod unary_op;
mod movement_op;
use binary_op::{add, mul, div, pow, sub, cmpeq};
use unary_op::{relu, log, exp, neg, reciprocal, sign};
use movement_op::{shrink, pad, flip, masked_fill};
use reduce_op::{sum, max};

const PAR_THRESHOLD: usize = 65536;

#[pyfunction]
fn noop<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let flat_shape = out_shape.iter().product();
    let ndim = out_shape.len();
    let x = x.as_slice()?;

    let mut ret = vec![0.; flat_shape];
    let ret_slice = ret.as_mut_slice();

    let mut flat_stride = vec![1; ndim];
    if ndim > 0 {
        for i in (0..ndim-1).rev() {
            flat_stride[i] = flat_stride[i+1] * out_shape[i+1];
        }
    }

    if stride == flat_stride {
        // contiguous fast path -> memcpy-equivalent
        if flat_shape >= PAR_THRESHOLD {
            ret_slice.par_iter_mut().enumerate().for_each(|(i, r)| *r = x[i]);
        } else {
            ret_slice.copy_from_slice(&x[..flat_shape]);
        }
        return Ok(ret.into_pyarray(py));
    }

    if flat_shape >= PAR_THRESHOLD {
        ret_slice.par_iter_mut().enumerate().for_each(|(j, r)| {
            let mut x_idx = 0;
            for k in 0..ndim {
                let idx = (j / flat_stride[k]) % out_shape[k];
                x_idx += idx * stride[k]
            }
            *r = x[x_idx];
        });
    } else {
        for j in 0..flat_shape {
            let mut x_idx = 0;
            for k in 0..ndim {
                let idx = (j / flat_stride[k]) % out_shape[k];
                x_idx += idx * stride[k]
            }
            ret_slice[j] = x[x_idx];
        }
    }
    Ok(ret.into_pyarray(py))
}

#[pymodule]
fn rust_backend(m: &Bound<'_, PyModule>)-> PyResult<()>{
    m.add_function(wrap_pyfunction!(mul,m)?)?;
    m.add_function(wrap_pyfunction!(add,m)?)?;
    m.add_function(wrap_pyfunction!(div,m)?)?;
    m.add_function(wrap_pyfunction!(pow,m)?)?;
    m.add_function(wrap_pyfunction!(sub,m)?)?;
    m.add_function(wrap_pyfunction!(cmpeq,m)?)?;

    m.add_function(wrap_pyfunction!(relu,m)?)?;
    m.add_function(wrap_pyfunction!(log,m)?)?;
    m.add_function(wrap_pyfunction!(exp,m)?)?;
    m.add_function(wrap_pyfunction!(reciprocal,m)?)?;
    m.add_function(wrap_pyfunction!(neg,m)?)?;
    m.add_function(wrap_pyfunction!(sign,m)?)?;

    m.add_function(wrap_pyfunction!(sum,m)?)?;
    m.add_function(wrap_pyfunction!(max,m)?)?;

    m.add_function(wrap_pyfunction!(shrink,m)?)?;
    m.add_function(wrap_pyfunction!(pad,m)?)?;
    m.add_function(wrap_pyfunction!(flip,m)?)?;
    m.add_function(wrap_pyfunction!(masked_fill,m)?)?;

    m.add_function(wrap_pyfunction!(noop,m)?)?;
    Ok(())
}
