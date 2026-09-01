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
pub fn sum<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, shape: Vec<usize>, stride: Vec<usize>, out_shape: Vec<usize>, axes: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    reduce_op(py, x, shape, stride, out_shape, axes, true)
}

#[pyfunction]
pub fn max<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, shape: Vec<usize>, stride: Vec<usize>, out_shape: Vec<usize>, axes: Vec<usize>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    reduce_op(py, x, shape, stride, out_shape, axes, false)
}

// Vectorizable sum: independent accumulator lanes let LLVM use SIMD.
fn sum_vec(s: &[f32]) -> f32 {
    let mut a = [0.0f32; 8];
    let mut i = 0;
    while i + 8 <= s.len() {
        a[0] += s[i];
        a[1] += s[i+1];
        a[2] += s[i+2];
        a[3] += s[i+3];
        a[4] += s[i+4];
        a[5] += s[i+5];
        a[6] += s[i+6];
        a[7] += s[i+7];
        i += 8;
    }
    let mut acc = a.iter().sum();
    while i < s.len() {
        acc += s[i];
        i += 1;
    }
    acc
}

fn max_vec(s: &[f32]) -> f32 {
    let mut a = [f32::NEG_INFINITY; 4];
    let mut i = 0;
    while i + 4 <= s.len() {
        for (lane, acc) in a.iter_mut().enumerate() {
            *acc = acc.max(s[i + lane]);
        }
        i += 4;
    }
    let mut m = a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    while i < s.len() {
        m = m.max(s[i]);
        i += 1;
    }
    m
}

fn reduce_op<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f32>,
    shape: Vec<usize>,
    stride: Vec<usize>,
    out_shape: Vec<usize>,
    axes: Vec<usize>,
    is_sum: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let out_size: usize = out_shape.iter().product();
    let x = x.as_slice()?;

    let mut ret = vec![0.; out_size];
    let ret_slice = ret.as_mut_slice();

    let mut reduce_size = 1;
    for &ax in &axes {
        reduce_size *= shape[ax];
    }

    let mut reduce_divs = vec![1; axes.len()];
    let mut div = 1;
    for i in (0..axes.len()).rev() {
        reduce_divs[i] = div;
        div *= shape[axes[i]];
    }
    let out_divs = gen_stride(&out_shape);

    let mut out_axis_map = vec![None; shape.len()];
    let mut od = 0;
    for k in 0..shape.len() {
        if shape.len() != out_shape.len() {
            if !axes.contains(&k) {
                out_axis_map[k] = Some(od);
                od += 1;
            }
        } else {
            out_axis_map[k] = Some(od);
            od += 1;
        }
    }

    let mut axes_map = vec![None; shape.len()];
    for (ridx, &ax) in axes.iter().enumerate() {
        axes_map[ax] = Some(ridx);
    }

    let contiguous = stride == gen_stride(&shape);

    if contiguous && out_size == 1 {
        if is_sum {
            ret_slice[0] = x.par_iter().sum();
        } else {
            ret_slice[0] = x.par_iter().copied().reduce(|| f32::NEG_INFINITY, f32::max);
        }
        return Ok(ret.into_pyarray(py));
    }

    if contiguous {
        let ndim = shape.len();
        let mut sorted_axes: Vec<usize> = axes.clone();
        sorted_axes.sort_unstable();
        let n_red = sorted_axes.len();
        let trailing_block = n_red > 0 && n_red <= ndim
            && (0..n_red).all(|o| sorted_axes[o] == ndim - n_red + o);

        if trailing_block && reduce_size > 1 {
            let total_work = out_size * reduce_size;
            if total_work >= PAR_THRESHOLD {
                ret_slice.par_iter_mut().enumerate().for_each(|(i, r)| {
                    let start = i * reduce_size;
                    let s = &x[start..start + reduce_size];
                    if is_sum {
                        *r = sum_vec(s);
                    } else {
                        *r = max_vec(s);
                    }
                });
            } else {
                for i in 0..out_size {
                    let start = i * reduce_size;
                    let s = &x[start..start + reduce_size];
                    if is_sum {
                        ret_slice[i] = sum_vec(s);
                    } else {
                        ret_slice[i] = max_vec(s);
                    }
                }
            }
            return Ok(ret.into_pyarray(py));
        }

        // General contiguous reduce: precompute reduce-axis base offsets for j.
        let base_j: Vec<isize> = (0..reduce_size).map(|j| {
            let mut off = 0isize;
            for (ri, &ax_) in axes.iter().enumerate() {
                let c = (j / reduce_divs[ri]) % shape[ax_];
                off += (c * stride[ax_]) as isize;
            }
            off
        }).collect();

        if out_size >= PAR_THRESHOLD {
            ret_slice.par_iter_mut().enumerate().for_each(|(i, r)| {
                let mut base_i = 0isize;
                for k in 0..shape.len() {
                    if let Some(od) = out_axis_map[k] {
                        let c = (i / out_divs[od]) % out_shape[od];
                        base_i += (c * stride[k]) as isize;
                    }
                }
                if is_sum {
                    let mut acc = 0.0;
                    for &bj in &base_j {
                        acc += x[(base_i + bj) as usize];
                    }
                    *r = acc;
                } else {
                    let mut acc = f32::NEG_INFINITY;
                    for &bj in &base_j {
                        acc = x[(base_i + bj) as usize].max(acc);
                    }
                    *r = acc;
                }
            });
        } else {
            for i in 0..out_size {
                let mut base_i = 0isize;
                for k in 0..shape.len() {
                    if let Some(od) = out_axis_map[k] {
                        let c = (i / out_divs[od]) % out_shape[od];
                        base_i += (c * stride[k]) as isize;
                    }
                }
                if is_sum {
                    let mut acc = 0.0;
                    for &bj in &base_j {
                        acc += x[(base_i + bj) as usize];
                    }
                    ret_slice[i] = acc;
                } else {
                    let mut acc = f32::NEG_INFINITY;
                    for &bj in &base_j {
                        acc = x[(base_i + bj) as usize].max(acc);
                    }
                    ret_slice[i] = acc;
                }
            }
        }
        return Ok(ret.into_pyarray(py));
    }

    // General strided path.
    if out_size >= PAR_THRESHOLD {
        ret_slice.par_iter_mut().enumerate().for_each(|(i, r)| {
            let mut acc = if is_sum { 0.0 } else { f32::NEG_INFINITY };
            for j in 0..reduce_size {
                let mut x_idx = 0;
                for k in 0..shape.len() {
                    let idx = if let Some(r_idx) = axes_map[k] {
                        (j / reduce_divs[r_idx]) % shape[k]
                    } else {
                        let od = out_axis_map[k].unwrap();
                        (i / out_divs[od]) % shape[k]
                    };
                    x_idx += idx * stride[k];
                }
                if is_sum {
                    acc += x[x_idx];
                } else {
                    acc = x[x_idx].max(acc);
                }
            }
            *r = acc;
        });
    } else {
        for i in 0..out_size {
            let mut acc = if is_sum { 0.0 } else { f32::NEG_INFINITY };
            for j in 0..reduce_size {
                let mut x_idx = 0;
                for k in 0..shape.len() {
                    let idx = if let Some(r_idx) = axes_map[k] {
                        (j / reduce_divs[r_idx]) % shape[k]
                    } else {
                        let od = out_axis_map[k].unwrap();
                        (i / out_divs[od]) % shape[k]
                    };
                    x_idx += idx * stride[k];
                }
                if is_sum {
                    acc += x[x_idx];
                } else {
                    acc = x[x_idx].max(acc);
                }
            }
            ret_slice[i] = acc;
        }
    }

    Ok(ret.into_pyarray(py))
}
