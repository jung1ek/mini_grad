from collections import namedtuple
from minigrad.ops import LazyOp, ReduceOps


def broadcast_shapes(*shapes):
    """NumPy-style broadcasting of shape tuples (right aligned)."""

    if not shapes:
        return ()
    ndim = max(len(s) for s in shapes)
    padded = [(1,) * (ndim - len(s)) + tuple(s) for s in shapes]
    out = []
    for dims in zip(*padded):
        size = 1
        for d in dims:
            if d == 1:
                continue
            if size == 1:
                size = d
            elif size != d:
                raise ValueError(f"shapes {shapes} are not broadcastable")
        out.append(size)
    return tuple(out)


# normalized the axes
def normalize_axis(axis, ndim):
    """Normalize axis indices to be non-negative and within the number of dimensions."""

    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, int):
        axis = (axis,)
    return tuple(a if a >= 0 else a + ndim for a in axis)

# add 1 dims to the reduced axes, for keepdim false, 
def keepdim_shape_from_reduced(out_shape, axes, ndim):
    """Given the output shape of a reduction operation, the axes that were reduced,
    and the original number of dimensions, return the shape with size-1 dimensions
    inserted at the reduced axes (for keepdim=True)."""

    shape = list(out_shape)
    for ax in sorted(axes):
        shape.insert(ax, 1)
    assert len(shape) == ndim
    return tuple(shape)

# axis based on the old shape and new shape
def shape_to_axis(old_shape, new_shape):
    """Given an old shape and a new shape (after reduction), return the axes that were reduced."""

    assert len(old_shape) == len(new_shape), "reduce shapes must have same dimensions"
    return tuple([i for i,(a,b) in enumerate(zip(old_shape, new_shape)) if a != b])

# new shape based on the axis to sum
def reduce_shape(shape, axis,keepdim=False):
    """Given a shape and an axis (or axes) to reduce, return the new shape."""

    # convert axis in to list of axes
    ndim = len(shape)
    if axis is None:
        axes = list(range(ndim))
    elif isinstance(axis, int):
        axes = [axis%ndim]
    else:
        axes = [(a%ndim) for a in axis]
    
    if keepdim:
        # change reduce axis to 1
        new_shape = [1 if i in axes else shape[i] for i in range(ndim)]
    else:
        # drop the reduced axis
        new_shape = [shape[i] for i in range(ndim) if i not in axes]
    return tuple(new_shape)

# Arguments for convolution operations, encapsulated in a named tuple for clarity.
ConvArgs = namedtuple("ConvArgs",['H', 'W', 'groups', 'rcout', 'cin', 'oy', 'ox', 'iy', 'ix', 'sy', 'sx', 'bs', 'cout', 'py', 'py_', 'px', 'px_', 'dy', 'dx', 'out_shape'])
def get_conv_args(x_shape, w_shape, stride=1, groups=1, padding=0, dilation=1, out_shape=None):
    """Given the input tensor shape, weight tensor shape, and convolution parameters, 
    return a ConvArgs namedtuple containing the computed convolution parameters."""

    cout,cin,H,W = w_shape
    sy,sx = (stride, stride) if isinstance(stride, int) else stride
    if not isinstance(padding, int) and len(padding) == 4:
        px,px_,py,py_ = padding
    else:
        py,px = (padding, padding) if isinstance(padding, int) else padding
        py_, px_ = py, px
    dy,dx = (dilation, dilation) if isinstance(dilation, int) else dilation
    bs,cin_,iy,ix = x_shape

    # this can change px_ and py_ to make the out_shape right
    if out_shape is not None:
        py_ = (out_shape[2] - 1) * sy + 1 + dy * (H-1) - iy - py
        px_ = (out_shape[3] - 1) * sx + 1 + dx * (W-1) - ix - px

    # output spatial size, (h,w)
    oy = (iy + py + py_ - dy * (H-1) - 1)//sy + 1
    ox = (ix + px + px_ - dx * (W-1) - 1)//sx + 1
    if cin*groups != cin_:
        raise Exception(f"Input Tensor shape {x_shape} does not match the shape of the weights {w_shape}. ({cin*groups} vs. {cin_})")
    assert cout % groups == 0 and (out_shape is None or out_shape == (bs, cout, oy, ox))
    return ConvArgs(H, W, groups, cout//groups, cin, oy, ox, iy, ix, sy, sx, bs, cout, py, py_, px, px_, dy, dx, (bs, cout, oy, ox))


# ----- GPU Shape helpers and opencl kernal index gen ----

def is_contiguous(shape, stride):
    """Check if tensor is contiguous (C-order)"""

    if not stride:
        return True
    expected_stride = gen_stride(shape)
    return tuple(stride) == tuple(expected_stride)

def gen_stride(shape):
    """Generate C-order strides for a given shape."""

    stride = [1] * len(shape)
    for i in range(len(shape)-2, -1, -1):
        stride[i] = stride[i+1] * shape[i+1]
    return tuple(stride)

def stride_broadcast(orig_shape, target_shape, orig_stride):
    """Given an original shape and stride, and a target broadcasted shape,
    return the new stride that corresponds to the broadcasted shape."""

    assert len(orig_shape) == len(target_shape) == len(orig_stride)
    out = []
    for os, ts, st in zip(orig_shape, target_shape, orig_stride):
        if os == ts:
            out.append(st)
        elif os == 1:
            out.append(0)
        else:
            raise ValueError(f"Invalid broadcast for shape {orig_shape} with stride"\
                             f"{orig_stride} -> broadcasted shape {target_shape}")
    return tuple(out)

def gen_index(buf,shape, strides, name, reduce_axes=None, reduce_var="r", prefix="",out_shape=None,gid_var="gid"):
    """Generate C-like indexing code for a tensor, with optional reduction axes."""

    reduce_axes = reduce_axes or []
    code = []
    
    # contiguous fast path
    if not reduce_axes and not hasattr(buf, "offset") \
            and tuple(strides) == gen_stride(shape):
        code.append(f"int {name}_idx = {gid_var};")
        return code
    
    # For reduce operations, we need to use out_shape for gid indexing
    # and shape for the full tensor indexing
    gid_shape = out_shape if (reduce_axes and out_shape) else shape

    # gid divs
    divs = []
    div = 1
    for d in reversed(gid_shape):
        divs.append(div)
        div *= d
    divs = list(reversed(divs))

    # reduce divs
    reduce_divs = []
    if reduce_axes:
        div = 1
        for ax in reversed(reduce_axes):
            reduce_divs.append(div)
            div *= shape[ax]
        reduce_divs = list(reversed(reduce_divs))
    out_dim = 0
    # When the reduced output keeps the reduced dims as size-1 (keepdim),
    # gid_shape has the same length as `shape` and the divs array is aligned
    # with the source dim indices; the running out_dim counter would then
    # compress the layout and index divs at the wrong position (which mis-
    # decomposes gid across a size-1 dim in the middle).
    keepdim = reduce_axes and out_shape and (len(out_shape) == len(shape))
    for i, d in enumerate(shape):
        if i in reduce_axes:
            ridx = reduce_axes.index(i)
            code.append(
                f"int {prefix}i{i} = ({reduce_var} / {reduce_divs[ridx]}) % {d};"
            )
        else:
            dij = i if keepdim else out_dim
            code.append(
                f"int {prefix}i{i} = ({gid_var} / {divs[dij]}) % {d};"
            )
            out_dim+=1

    expr_terms = [f"{prefix}i{i}*{strides[i]}" for i in range(len(shape))]
    if hasattr(buf, "offset"):
        expr_terms += [f"{buf.offset[i]}*{strides[i]}" for i in range(len(shape))]
    expr = " + ".join(expr_terms)
    code.append(f"int {name}_idx = {expr};")
    return code

def gen_index_with_padding(buf, shape, strides, name, reduce_axes=None, reduce_var="r",prefix="", out_shape=None, gid_var="gid"):
    """
    Generate C-like indexing code for a tensor, with optional reduction axes
    and optional padding (out-of-bounds values return 0.0f).
    
    padding: list of tuples [(pad_before_dim0, pad_after_dim0), ...] same length as shape
    """

    reduce_axes = reduce_axes or []
            
    code = []
    padding = buf.padding if hasattr(buf,"padding") else [(0,0)]*len(shape)

    # contiguous fast path: flat layout matches gid with no padding/broadcast/offset
    if not reduce_axes and not hasattr(buf, "padding") \
            and not hasattr(buf, "offset") and not hasattr(buf, "base_offset") \
            and tuple(strides) == gen_stride(shape):
        code.append(f"int {name}_idx = {gid_var};")
        return code
    
    # For reduce operations, we need to use out_shape for gid indexing
    # and shape for the full tensor indexing
    gid_shape = out_shape if (reduce_axes and out_shape) else shape

    # gid divs
    divs = []
    div = 1
    for d in reversed(gid_shape):
        divs.append(div)
        div *= d
    divs = list(reversed(divs))
    # reduce divs
    reduce_divs = []
    if reduce_axes:
        div = 1
        for ax in reversed(reduce_axes):
            reduce_divs.append(div)
            div *= shape[ax]
        reduce_divs = list(reversed(reduce_divs))
    
    out_dim = 0
    keepdim = reduce_axes and out_shape and (len(out_shape) == len(shape))
    for i, d in enumerate(shape):
        pad_before, pad_after = padding[i]
        if i in reduce_axes:
            ridx = reduce_axes.index(i)
            code.append(
                f"int {prefix}i{i} = ({reduce_var} / {reduce_divs[ridx]}) % {d};"
            )
            if hasattr(buf,"padding"):
                code.append(f"int {prefix}i{i}_padded = {prefix}i{i} - {pad_before};")
                code.append(
                    f"bool {prefix}i{i}_valid = ({prefix}i{i}_padded >= 0) && "
                    f"({prefix}i{i}_padded < {d - pad_before - pad_after});"
                )
        else:
            # compute index for this dimension
            dij = i if keepdim else out_dim
            code.append(
                f"int {prefix}i{i} = ({gid_var} / {divs[dij]}) % {d};"
            )
            out_dim += 1
            if hasattr(buf,"padding"):
                # Apply padding logic
                if pad_before > 0 or pad_after > 0:
                    # Compute shifted index
                    code.append(f"int {prefix}i{i}_padded = {prefix}i{i} - {pad_before};")
                    # Validity check; the valid range is the ORIGINAL size
                    code.append(
                        f"bool {prefix}i{i}_valid = ({prefix}i{i}_padded >= 0) && "
                        f"({prefix}i{i}_padded < {d - pad_before - pad_after});"
                    )
                else:
                    code.append(f"int {prefix}i{i}_padded = {prefix}i{i};")
                    code.append(f"bool {prefix}i{i}_valid = true;")

    # Compute final flat index
    if hasattr(buf,"padding"):
        ivar = [f"{prefix}i{i}_padded" for i in range(len(shape))]
    else:
        ivar = [f"{prefix}i{i}" for i in range(len(shape))]
    # The offset constant is precomputed in buf.base_offset using the ORIGINAL
    # (positive) strides, so it composes correctly with negative (flip) strides.
    expr_terms = [f"{ivar[i]}*{strides[i]}" for i in range(len(shape))]
    base = getattr(buf, "base_offset", 0)
    expr = " + ".join(expr_terms) + (f" + {base}" if base else "")

    code.append(f"int {name}_idx = {expr};")
    
    if hasattr(buf,"padding"):
        # Overall validity mask (all dims must be valid)
        valid_terms = [f"{prefix}i{i}_valid" for i in range(len(shape))]
        code.append(f"bool {name}_valid = " + " && ".join(valid_terms) + ";")

        # Load value with padding
        code.append(f"float {name}_val = {name}_valid ? {name}[{name}_idx] : 0.0f;")

    return code

def find_reduce(node, shape, _seen=None):
    """Recursively search for a reduction operation in the computation graph starting from `node`.
    Returns a tuple of (reduce_node, reduce_shape) if found, otherwise (None, None)."""

    if not isinstance(node, LazyOp):
        return None, None

    if _seen is None:
        _seen = set()
    if id(node) in _seen:
        return None, None
    _seen.add(id(node))

    # Search children first (depth-first, post-order traversal)
    for s in getattr(node, "src", []):
        # Handle LazyBuffer wrapper
        if hasattr(s, "op"):
            r, sh = find_reduce(s.op, s.shape, _seen)
            if r is not None:
                return r, sh
        # Handle direct LazyOp
        elif isinstance(s, LazyOp):
            r, sh = find_reduce(s, shape, _seen)
            if r is not None:
                return r, sh
    
    # Only check current node if no reduce found in children
    if node.op in ReduceOps and isinstance(node, LazyOp):
        return node, shape
    return None, None


def replace_node(node, target, replacement, _memo=None):
    """Recursively replace a target node in the computation graph with a replacement node.
    This function traverses the graph starting from `node`, and replaces any occurrence of
    `target` with `replacement`. It returns a new graph with the replacement applied.

    LazyBuffer rebuilds are memoized by identity so a shared subgraph (DAG) is
    rebuilt once instead of being duplicated for every path. Repeated schedule
    passes would otherwise grow the graph exponentially."""

    if _memo is None:
        _memo = {}

    def rec_buffer(s):
        if getattr(s, "realized", None) is not None:
            return s
        if not hasattr(s, "op"):
            return rec(s)
        key = id(s)
        if key in _memo:
            return _memo[key]
        # Reserve the slot before recursing to be safe against diamonds.
        new_op = replace_node(s.op, target, replacement, _memo)
        new_buf = type(s)(s.shape, s.device, s.op_type, new_op)
        _memo[key] = new_buf
        return new_buf

    def rec(node):
        if node is target:
            return replacement
        if not hasattr(node, "src"):
            return node
        if getattr(node, "realized", None) is not None:
            return node
        new_src = []
        for s in node.src:
            if getattr(s, "realized", None) is not None:
                new_src.append(s)
            elif hasattr(s, "op"):
                new_src.append(rec_buffer(s))
            else:
                new_src.append(rec(s))
        return LazyOp(node.op, tuple(new_src), arg=node.arg)

    return rec(node)
