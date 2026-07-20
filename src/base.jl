module base
export Value, backward

# BASE.JL defines the Value data structures which can be used to store mathematical expressions operators and their correspondent gradients
# Functions defined here are: 
#	backward - does backward gradient calculation based on current node in a DAG structure
mutable struct Value
    data::Float64
    grad::Float64
    _backward::Function
    _children::Tuple
    _op::String
    label::String
end

Value(x) = Value(x, 0.0, () -> nothing, (), "", "")

Base.show(io::IO, val::Value) =
    print(io, "Value(data=$(val.data))")

function Base.:-(a::Value)
    return a * -1
end

function Base.:+(a::Value, b::Value)
    out = Value(a.data + b.data, 0.0, () -> nothing, (a, b), "+", "")

    out._backward = () -> begin # addition only propagates the gradient
        a.grad += 1.0 * out.grad
        b.grad += 1.0 * out.grad
    end
    out
end
Base.:+(a::Value, b) = a + Value(b)
Base.:+(a, b::Value) = Value(a) + b

Base.:-(a::Value, b) = a - Value(b)
Base.:-(a, b::Value) = Value(a) + b
Base.:-(a::Value, b::Value) = a + (-b)

function Base.:*(a, b) 
    if !(a isa Value)
        a = Value(a)
    end
    if !(b isa Value)
        b = Value(b)
    end

    out = Value(a.data * b.data, 0.0, () -> nothing, (a, b), "*", "")
    out._backward = () -> begin
        a.grad += (b.data) * out.grad
        b.grad += (a.data) * out.grad
    end
    out
end

function Base.:/(a::Value, b::Value)
    a * b^(-1)
end

function Base.:^(a::Value, b)
    @assert b isa Union{Integer, AbstractFloat}
    out = Value(a.data^b, 0.0, () -> nothing, (a,), "pow", "")

    out._backward = () -> begin
        a.grad += (b * a.data ^ (b - 1)) * out.grad
    end
    out
end

function Base.inv(a::Value)
    out = Value(1.0 / a.data, 0.0, () -> nothing, (a,), "inv", "")

    out._backward = () -> begin
        a.grad += (-1.0 / (a.data^2)) * out.grad
    end
    out
end

function Base.tanh(a::Value)
    t = tanh(a.data)
    out =  Value(t, 0.0, () -> nothing, (a,), "tanh", "")
    out._backward = () -> begin
        a.grad += (1 - t^2) * out.grad
    end
    out
end

function Base.exp(a::Value)
    x = a.data
    out = Value(exp(x), 0.0, () -> nothing, (a,), "exp", "")

    out._backward = () -> begin
        a.grad += out.data * out.grad
    end
    out
end

##### BACKWARD PASS DEFINITION - builds a DAG topology for backpropagation of the expressions

function backward(o::Value)
    topo = []
    visited = []
    function build_topo(v)
        if !(v in visited)
            push!(visited, v)
            for child in v._children
                build_topo(child)
            end
            push!(topo, v)
        end
    end 
    build_topo(o)

    o.grad = 1.0
    for node in reverse(topo)
        node._backward()
    end
end

prev(v::Value) = v._children
op(v::Value) = v._op


# GRAPH RELATED FUNCTIONS IN ORDER TO GENERATE SVG VISUALIZATION OF THE EXPRESSION GRAPH 
#	trace - builds nodes and edges list
#	draw_dot - draws the SVG output to be parsed at GraphViz

function trace(root)
    nodes = []
    edges = []

    function build(v)
        if !(v in nodes)
            push!(nodes, v)  
            for child in prev(v) 
                push!(edges, (child, v))
                build(child)
            end
        end
    end
    build(root)
    return nodes, edges
end


function draw_dot(root)
    nodes, edges = trace(root)

    io = IOBuffer()

    println(io, "digraph G {")
    println(io, "rankdir=LR;")

    for n in nodes
        uid = objectid(n)

        println(io,
            "\"$uid\" [label=\"{ $(n.label) | data $(n.data) | grad $(n.grad) }\", shape=record];")

        if op(n) != ""
            println(io,
                "\"$(uid)n\" [label=\"$(op(n))\"];")
            println(io,
                "\"$(uid)n\" -> \"$uid\";")
        end
    end

    for (src, dst) in edges
        println(io,
            "\"$(objectid(src))\" -> \"$(objectid(dst))n\";")
    end

    println(io, "}")

    return String(take!(io))
end

end
