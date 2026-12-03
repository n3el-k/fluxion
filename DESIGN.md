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
