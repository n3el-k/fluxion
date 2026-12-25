# fluxion 

Look at the following example.
a = 2, b = 3.
c = a * b   // 6
d = c + a   // 8

Expected gradients after d.backward(): a = 4, b = 2, c = 1, d = 1

## What does a node hold?

By trying to find gradient of the output (the node where backward() is called) with respect to the other nodes, it is clear what each node values needs to hold to allow the program to find the gradient.

- value: a number, its computed at the start; either provided as input, or calculated through an operation of inputs
- gradient: the partial deriative of the output with respect to the current node. It starts at the output and gets pushed downward through the computation tree
- inputs: we need them during backward for two reasons: to know which nodes to pass gradient to, and because the local derivative can use their values
- operation: either + or * (relu and tanh later). Needed because the operation decides the local derivative
    - If +, local derivative is 1
    - If *, local derivative is the value of the other input

## Order of backward()
- The output's gradient starts at 1 (partial deriative of the output with respect to itself). Every other node's gradient starts at 0
- Each node passes gradient to its input by: (their gradient) += this node gradient x local derivative  
    - += not =, because a node used in several places collects gradient from every path
- *RULE*: a node may only pass gradient on after all nodes that use this node have passed gradient into it
    - Since if a node goes too early, then unfinished gradients are being used 
    - This ordering is called *topological sort* and we walk in reverse from output to inputs

## Ownership
- A Value holds a shared_ptr to a node. The node holds the data: value, gradient, inputs, operation
    - Copying a Value copies the shared_ptr, so both copies refer to the same node
- A node survives after its variable goes out of scope if another node's inputs still hold a shared_ptr to it
- A node is destroyed when no shared_ptr owns it anymore
    - Going out of scope only drops one shared_ptr, so it only destroys the node if that was the last one
- shared_ptr and not unique_ptr, because one node can be used by several others (a is an input of both c and d)
- No cycles: a node's inputs already exist when it is created, and inputs never change, so pointers only go from results back to inputs

## How a node remembers inputs
- A node stores shared_ptrs to its input nodes, not copies of their numbers. backward() needs to reach the real input nodes to add to their gradients
- Inputs are stored while building the graph (forward). backward() only follows them
- + and * have two inputs, relu and tanh have one, and a starting value like a = 2 has none

## Rules
- Locals are not stored. They are computed during backward() from the operation and the values
- Values must not change between forward and backward()

## limitations so far
- A deep graph can overflow the stack for visit


<!-- Outline for Milestone 1. Answer each in your own words, then delete the prompts. -->

### Decisions already made (Milestone 1)
<!-- Copy the three rules from CLAUDE.md here (dtype, Tensor core vs autograd,
     all allocation through Storage) and add one line each on *why*. -->

     1. dtype support (even if oinly supporting float32 for now)
     2. Tensor core doesn't depend on autograd. A tensor can exist without graph nodes
     3. All allocation goes through Storage. We never call new directly, so we can replace with Metal or Cuda.

### Storage vs Tensor
Storage is a block of untyped bytes on a device. It holds the bytes, their size in bytes, and the device they live on (see dtype and Backend). A tensor points to that storage, and holds the information on how to use it. This includes memory offset, dtype, strides and shape. Tensors share ownership of their storage. Multiple tensors can point to the same storage (this makes operations like slicing cheap.) It's a shared pointer, and when all shared pointers are deleted, the storage is freed.

### Shape, strides, offset

Example: storage holds `0 1 2 3 4 5`, viewed as a 3x2 tensor:

```
0 1
2 3
4 5
```

- shape = (3, 2)
- strides = (2, 1), worked out going backwards from the last dimension. Moving one column over is the next position in storage (stride 1); moving one row down is 2 positions.
- Element (i, j) is at storage position `offset + 2i + j`. Here offset = 0. Check: (2, 1) → 5.

Storage offset: slicing `t[1,:]` gives the row `2 3`, whose first element is at storage position 2, so offset = 2.

Indexing follows NumPy/PyTorch:
- A plain number drops that dimension: `t[1,:]` has shape (2,), strides (1), offset 2. Check: element 0 → 2 + 1·0 = 2, element 1 → 3.
- A range keeps it: `t[1:2,:]` has shape (1, 2), strides (2, 1), offset 2. Slicing doesn't change the jump sizes, only where you start. Check: (0, 1) → 2 + 0 + 1 = 3.

3-D example: a 2x3x4 tensor has strides (12, 4, 1).
- Last dimension: the next element, 1 step.
- Middle dimension: skip one row of 4.
- First dimension: skip a whole 3x4 block, 12 elements.

General rule, going backwards from the last dimension:
- the last stride is 1
- `stride[k-1] = stride[k] * shape[k]`

Check on 2x3x4: stride[2] = 1, stride[1] = 1·4 = 4, stride[0] = 4·3 = 12.
For the 2x3x4 tensor, element (i, j, k) is at `offset + 12i + 4j + k`. Check: (1, 2, 3) → 0 + 12 + 8 + 3 = 23, the last element.

General form, which works for any tensor (including transposed ones), since it only uses that tensor's own offset and strides:

`position(i, j, k) = offset + stride[0]·i + stride[1]·j + stride[2]·k`


### dtype
The dtype lives only in the tensor header, like current PyTorch.

Why: Storage is just bytes on a device, so backends can swap easily.

What follows from that:
- Storage knows its size in bytes, not elements.
- Shape, strides and offset are counted in elements. Convert to bytes only when reading, using the element size of the tensor's dtype.
- Anything that reads elements checks the tensor's dtype first, so reading an int8 tensor as float32 fails loudly instead of returning garbage.
- Quantization info for int8 later (scale, zero-point) also goes in the tensor header, not in Storage.
- Pointing a second tensor with another dtype at the same bytes reinterprets the bits. It is not a conversion. A real conversion writes new values into a new Storage.

If an op gets a dtype it doesn't support, it throws an exception (unsupported dtype), see Errors.

### Views
As described, views are another way to look at the storage buffer. No data moves and the data stays as is.

**transpose:** `transpose(a, b)` swaps dimensions a and b: shape[a] and shape[b] swap, and stride[a] and stride[b] swap. The offset stays the same, because element (0, 0, ...) doesn't move.

**Contiguous:** reading the tensor row by row walks through storage in order, with no jumps back and no gaps.
- Check: recompute the strides from the shape with the backwards rule, and compare them to the tensor's actual strides. Contiguous if they're equal. Except: size-1 dimensions and empty tensors (will be contigious)
- Example: `t` (shape (3, 2), strides (2, 1)) is contiguous. `t.transpose(0, 1)` (shape (2, 3), strides (1, 2)) is not, since the rule gives (3, 1) for shape (2, 3). It reads `0 2 4 1 3 5`.

**view:** `view(shape)` returns a view with a new shape if the tensor is contiguous, and throws an error if it isn't. There is no way to change the shape of a non-contiguous tensor yet (see `reshape` below).

Why throw instead of silently copying: with a silent copy, writing into the result would change the original only when it happened to be contiguous. The same code would behave differently depending on memory layout. Throwing makes every copy visible in the code (same as PyTorch's `view()`, hence the name). A `reshape` that copies when needed, like PyTorch's, may come later, together with `contiguous()`, which copies a tensor into fresh storage in row-by-row order. `reshape` would call `contiguous()` if needed, then `view`. Neither is written yet.

### Element-wise ops

Same scalar op at every position: `out[i, j] = a[i, j] + b[i, j]`.

Loop over the logical indices (i, j, ...) of the shape, not over storage. For each index, convert it into a storage position separately for each tensor, using that tensor's own offset and strides. Then do the op. This works whatever the strides are (e.g. when `b` is a transpose).

Looping over any number of dimensions: keep one index list, and step it like an odometer.
- Bump the last position by 1.
- When a position passes its max (shape[k] - 1), reset it to 0 and bump the position before it. Repeat as far left as needed.
- Example (2x3x4): `[0,2,3] → [1,0,0]`.

Stopping: count the elements visited, and stop when the counter equals numel (the number of elements = product of the shape).
- Shape (2, 0): numel = 0, so the loop body never runs. Check the counter before the body, not after.
- Shape `()` (a 0-d scalar): numel = 1 (product of no sizes), so it runs once, with an empty index list and position = offset.
`out` is a fresh tensor: same shape as the inputs, new storage, strides computed with the backwards rule. So `out` is always contiguous, whatever the inputs' strides were, and the next op (or a `view`) can use it directly.

`a` and `b` must have exactly the same shape, otherwise it's a shape error. Broadcasting relaxes this in Milestone 2.

### Errors
Rule: exceptions for caller mistakes, `assert` for internal bugs.

- **Caller mistakes, so exceptions.** They can happen in a correct program with bad input, so they must be caught in Release builds too:
  - `a + b` with different shapes
  - `view` on a non-contiguous tensor, or to a shape with a different number of elements
  - an out-of-range index, e.g. `t[5, 0]` on a 3x2 tensor
  - an op getting an unsupported dtype
- **Internal bugs, so `assert`.** If one fires, fluxion itself is wrong. Asserts are compiled out in Release (`NDEBUG`), so they cost nothing there. Planned, not in the code yet:
  - strides and shape have different lengths
  - a computed storage position falls outside the storage
- Check caller input once, at the public function, then let the inner loops (like the element-wise odometer) run without checks.

The future microcontroller runtime (no exceptions) is a separate codebase, so this doesn't affect it.

Exception types are fluxion's own, each inheriting from a standard one. Tests can check for the exact error, and callers can still catch the standard type.
- `fluxion::ShapeError : std::invalid_argument`: shape mismatch, bad `view` (including non-contiguous)
- `fluxion::IndexError : std::out_of_range`: index out of range
- `fluxion::DTypeError : std::invalid_argument`: unsupported dtype

### Backend / device hook
The device is recorded in Storage, like PyTorch. Storage has to free its own memory, and CPU and GPU memory are freed differently (`free` vs `cudaFree`). By then no tensor may be left to ask. A tensor gets its device from its storage.

Unlike dtype: dtype says how to read the bytes (so it's on the tensor), device says where the bytes physically are (so it's on the storage).

Mixing devices (`a` on CPU, `b` on GPU) throws. The caller moves data explicitly (e.g. a future `to(device)`), so expensive copies between devices are always visible in the code.

The CPU-or-GPU choice is made in one place that every op goes through, not inside each op. In Milestone 1 only the CPU exists, so nothing gets built for this yet: just keep each op's loop in one function that a CUDA version could later replace.
