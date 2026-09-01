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

#[pyfunction]
pub fn shrink<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<usize>, slice: Vec<(usize, usize)>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let flat_size: usize = out_shape.iter().product();
    let x = x.as_slice()?;

    let mut ret = vec![0.; flat_size];
    let ret_slice = ret.as_mut_slice();

    let mut offset = vec![0; slice.len()];
    for (i, (s, _)) in slice.iter().enumerate() {
        offset[i] += s;
    }

    let flat_stride = gen_stride(&out_shape);
    let ndim = out_shape.len();

    if flat_size >= PAR_THRESHOLD {
        ret_slice.par_iter_mut().enumerate().for_each(|(i, r)| {
            let mut x_idx = 0;
            for j in 0..ndim {
                let idx = (i / flat_stride[j]) % out_shape[j];
                x_idx += idx * stride[j] + offset[j] * stride[j];
            }
            *r = x[x_idx];
        });
    } else {
        for i in 0..flat_size {
            let mut x_idx = 0;
            for j in 0..ndim {
                let idx = (i / flat_stride[j]) % out_shape[j];
                x_idx += idx * stride[j] + offset[j] * stride[j];
            }
            ret_slice[i] = x[x_idx];
        }
    }
    Ok(ret.into_pyarray(py))
}

#[pyfunction]
pub fn pad<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, shape: Vec<usize>, stride: Vec<usize>, padding: Vec<(usize, usize)>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let flat_size: usize = out_shape.iter().product();
    let x = x.as_slice()?;

    let mut ret = vec![0.; flat_size];
    let ret_slice = ret.as_mut_slice();

    let mut offset = vec![0; padding.len()];
    for (i, (pb, _)) in padding.iter().enumerate() {
        offset[i] = -(*pb as isize);
    }

    let flat_stride = gen_stride(&out_shape);
    let ndim = out_shape.len();

    if flat_size >= PAR_THRESHOLD {
        ret_slice.par_iter_mut().enumerate().for_each(|(i, r)| {
            let mut x_idx = 0;
            let mut valid = true;
            for j in 0..ndim {
                let idx = (i / flat_stride[j]) % out_shape[j];
                let src_idx = idx as isize + offset[j];
                if src_idx < 0 || src_idx >= shape[j] as isize {
                    valid = false;
                    break;
                }
                x_idx += src_idx as usize * stride[j];
            }
            if valid {
                *r = x[x_idx];
            }
        });
    } else {
        for i in 0..flat_size {
            let mut x_idx = 0;
            let mut valid = true;
            for j in 0..ndim {
                let idx = (i / flat_stride[j]) % out_shape[j];
                let src_idx = idx as isize + offset[j];
                if src_idx < 0 || src_idx >= shape[j] as isize {
                    valid = false;
                    break;
                }
                x_idx += src_idx as usize * stride[j];
            }
            if valid {
                ret_slice[i] = x[x_idx];
            }
        }
    }
    Ok(ret.into_pyarray(py))
}

#[pyfunction]
pub fn flip<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<isize>, axes: Vec<usize>, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let flat_size: usize = out_shape.iter().product();
    let x = x.as_slice()?;

    let mut ret = vec![0.; flat_size];
    let ret_slice = ret.as_mut_slice();

    let mut stride = stride;
    let mut base: isize = 0;
    for &ax in &axes {
        base += (out_shape[ax] as isize - 1) * stride[ax];
        stride[ax] = -stride[ax];
    }

    let flat_stride = gen_stride(&out_shape);
    let ndim = out_shape.len();

    if flat_size >= PAR_THRESHOLD {
        ret_slice.par_iter_mut().enumerate().for_each(|(j, r)| {
            let mut x_idx = base;
            for k in 0..ndim {
                let idx = (j / flat_stride[k]) % out_shape[k];
                x_idx += idx as isize * stride[k];
            }
            *r = x[x_idx as usize];
        });
    } else {
        for j in 0..flat_size {
            let mut x_idx = base;
            for k in 0..ndim {
                let idx = (j / flat_stride[k]) % out_shape[k];
                x_idx += idx as isize * stride[k];
            }
            ret_slice[j] = x[x_idx as usize];
        }
    }
    Ok(ret.into_pyarray(py))
}

#[pyfunction]
pub fn masked_fill<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, stride: Vec<usize>, mask: Vec<bool>, value: f32, out_shape: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let flat_size: usize = out_shape.iter().product();
    let x = x.as_slice()?;

    let mut ret = vec![0.; flat_size];
    let ret_slice = ret.as_mut_slice();

    let flat_stride = gen_stride(&out_shape);
    let ndim = out_shape.len();

    if flat_size >= PAR_THRESHOLD {
        ret_slice.par_iter_mut().enumerate().for_each(|(i, r)| {
            let mut x_idx = 0;
            let mut m_idx = 0;
            for j in 0..ndim {
                let idx = (i / flat_stride[j]) % out_shape[j];
                x_idx += idx * stride[j];
                m_idx += idx * flat_stride[j];
            }
            *r = if mask[m_idx] { value } else { x[x_idx] };
        });
    } else {
        for i in 0..flat_size {
            let mut x_idx = 0;
            let mut m_idx = 0;
            for j in 0..ndim {
                let idx = (i / flat_stride[j]) % out_shape[j];
                x_idx += idx * stride[j];
                m_idx += idx * flat_stride[j];
            }
            ret_slice[i] = if mask[m_idx] { value } else { x[x_idx] };
        }
    }
    Ok(ret.into_pyarray(py))
}
